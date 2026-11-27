#include "polyast.h"

namespace polyregion::polyast {

Sym::Sym(std::vector<std::string> fqn) noexcept : fqn(std::move(fqn)) {}
size_t Sym::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(fqn)>()(fqn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Sym Sym::withFqn(const std::vector<std::string> &v_) const { return Sym(v_); }
POLYREGION_EXPORT bool Sym::operator!=(const Sym &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool Sym::operator==(const Sym &rhs) const { return (fqn == rhs.fqn); }

SourcePosition::SourcePosition(std::string file, int32_t line, std::optional<int32_t> col) noexcept
    : file(std::move(file)), line(line), col(col) {}
size_t SourcePosition::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(file)>()(file) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(line)>()(line) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(col)>()(col) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
SourcePosition SourcePosition::withFile(const std::string &v_) const { return SourcePosition(v_, line, col); }
SourcePosition SourcePosition::withLine(const int32_t &v_) const { return SourcePosition(file, v_, col); }
SourcePosition SourcePosition::withCol(const std::optional<int32_t> &v_) const { return SourcePosition(file, line, v_); }
POLYREGION_EXPORT bool SourcePosition::operator!=(const SourcePosition &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool SourcePosition::operator==(const SourcePosition &rhs) const {
  return (file == rhs.file) && (line == rhs.line) && (col == rhs.col);
}

Origin::Origin(std::optional<SourcePosition> pos, std::optional<std::string> source, std::optional<Sym> inlinedFrom) noexcept
    : pos(std::move(pos)), source(std::move(source)), inlinedFrom(std::move(inlinedFrom)) {}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
size_t Origin::hash_code() const { return 0; }
Origin Origin::withPos(const std::optional<SourcePosition> &v_) const { return Origin(v_, source, inlinedFrom); }
Origin Origin::withSource(const std::optional<std::string> &v_) const { return Origin(pos, v_, inlinedFrom); }
Origin Origin::withInlinedFrom(const std::optional<Sym> &v_) const { return Origin(pos, source, v_); }
POLYREGION_EXPORT bool Origin::operator!=(const Origin &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool Origin::operator==(const Origin &rhs) const { return true; }

Named::Named(std::string symbol, Type::Any tpe, Origin origin) noexcept
    : symbol(std::move(symbol)), tpe(std::move(tpe)), origin(std::move(origin)) {}
size_t Named::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(symbol)>()(symbol) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(tpe)>()(tpe) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(origin)>()(origin) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Named Named::withSymbol(const std::string &v_) const { return Named(v_, tpe, origin); }
Named Named::withTpe(const Type::Any &v_) const { return Named(symbol, v_, origin); }
Named Named::withOrigin(const Origin &v_) const { return Named(symbol, tpe, v_); }
POLYREGION_EXPORT bool Named::operator!=(const Named &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool Named::operator==(const Named &rhs) const {
  return (symbol == rhs.symbol) && (tpe == rhs.tpe) && (origin == rhs.origin);
}

TypeKind::Base::Base() = default;
uint32_t TypeKind::Any::id() const { return _v->id(); }
size_t TypeKind::Any::hash_code() const { return _v->hash_code(); }
bool TypeKind::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool TypeKind::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool TypeKind::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

TypeKind::None::None() = default;
uint32_t TypeKind::None::id() const { return variant_id; };
size_t TypeKind::None::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool TypeKind::None::operator==(const TypeKind::None &rhs) const { return true; }
POLYREGION_EXPORT bool TypeKind::None::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool TypeKind::None::operator<(const TypeKind::None &rhs) const { return false; }
POLYREGION_EXPORT bool TypeKind::None::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
TypeKind::None::operator TypeKind::Any() const { return std::static_pointer_cast<Base>(std::make_shared<None>(*this)); }
TypeKind::Any TypeKind::None::widen() const { return Any(*this); };

TypeKind::Ref::Ref() = default;
uint32_t TypeKind::Ref::id() const { return variant_id; };
size_t TypeKind::Ref::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool TypeKind::Ref::operator==(const TypeKind::Ref &rhs) const { return true; }
POLYREGION_EXPORT bool TypeKind::Ref::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool TypeKind::Ref::operator<(const TypeKind::Ref &rhs) const { return false; }
POLYREGION_EXPORT bool TypeKind::Ref::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
TypeKind::Ref::operator TypeKind::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Ref>(*this)); }
TypeKind::Any TypeKind::Ref::widen() const { return Any(*this); };

TypeKind::Integral::Integral() = default;
uint32_t TypeKind::Integral::id() const { return variant_id; };
size_t TypeKind::Integral::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool TypeKind::Integral::operator==(const TypeKind::Integral &rhs) const { return true; }
POLYREGION_EXPORT bool TypeKind::Integral::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool TypeKind::Integral::operator<(const TypeKind::Integral &rhs) const { return false; }
POLYREGION_EXPORT bool TypeKind::Integral::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
TypeKind::Integral::operator TypeKind::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Integral>(*this)); }
TypeKind::Any TypeKind::Integral::widen() const { return Any(*this); };

TypeKind::Fractional::Fractional() = default;
uint32_t TypeKind::Fractional::id() const { return variant_id; };
size_t TypeKind::Fractional::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool TypeKind::Fractional::operator==(const TypeKind::Fractional &rhs) const { return true; }
POLYREGION_EXPORT bool TypeKind::Fractional::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool TypeKind::Fractional::operator<(const TypeKind::Fractional &rhs) const { return false; }
POLYREGION_EXPORT bool TypeKind::Fractional::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
TypeKind::Fractional::operator TypeKind::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Fractional>(*this)); }
TypeKind::Any TypeKind::Fractional::widen() const { return Any(*this); };

TypeSpace::Base::Base() = default;
uint32_t TypeSpace::Any::id() const { return _v->id(); }
size_t TypeSpace::Any::hash_code() const { return _v->hash_code(); }
bool TypeSpace::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool TypeSpace::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool TypeSpace::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

TypeSpace::Global::Global() = default;
uint32_t TypeSpace::Global::id() const { return variant_id; };
size_t TypeSpace::Global::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool TypeSpace::Global::operator==(const TypeSpace::Global &rhs) const { return true; }
POLYREGION_EXPORT bool TypeSpace::Global::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool TypeSpace::Global::operator<(const TypeSpace::Global &rhs) const { return false; }
POLYREGION_EXPORT bool TypeSpace::Global::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
TypeSpace::Global::operator TypeSpace::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Global>(*this)); }
TypeSpace::Any TypeSpace::Global::widen() const { return Any(*this); };

TypeSpace::Local::Local() = default;
uint32_t TypeSpace::Local::id() const { return variant_id; };
size_t TypeSpace::Local::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool TypeSpace::Local::operator==(const TypeSpace::Local &rhs) const { return true; }
POLYREGION_EXPORT bool TypeSpace::Local::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool TypeSpace::Local::operator<(const TypeSpace::Local &rhs) const { return false; }
POLYREGION_EXPORT bool TypeSpace::Local::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
TypeSpace::Local::operator TypeSpace::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Local>(*this)); }
TypeSpace::Any TypeSpace::Local::widen() const { return Any(*this); };

TypeSpace::Private::Private() = default;
uint32_t TypeSpace::Private::id() const { return variant_id; };
size_t TypeSpace::Private::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool TypeSpace::Private::operator==(const TypeSpace::Private &rhs) const { return true; }
POLYREGION_EXPORT bool TypeSpace::Private::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool TypeSpace::Private::operator<(const TypeSpace::Private &rhs) const { return false; }
POLYREGION_EXPORT bool TypeSpace::Private::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
TypeSpace::Private::operator TypeSpace::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Private>(*this)); }
TypeSpace::Any TypeSpace::Private::widen() const { return Any(*this); };

TypeSpace::Constant::Constant() = default;
uint32_t TypeSpace::Constant::id() const { return variant_id; };
size_t TypeSpace::Constant::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool TypeSpace::Constant::operator==(const TypeSpace::Constant &rhs) const { return true; }
POLYREGION_EXPORT bool TypeSpace::Constant::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool TypeSpace::Constant::operator<(const TypeSpace::Constant &rhs) const { return false; }
POLYREGION_EXPORT bool TypeSpace::Constant::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
TypeSpace::Constant::operator TypeSpace::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Constant>(*this)); }
TypeSpace::Any TypeSpace::Constant::widen() const { return Any(*this); };

Type::Base::Base(TypeKind::Any kind) noexcept : kind(std::move(kind)) {}
uint32_t Type::Any::id() const { return _v->id(); }
size_t Type::Any::hash_code() const { return _v->hash_code(); }
TypeKind::Any Type::Any::kind() const { return _v->kind; }
bool Type::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool Type::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }

Type::Float16::Float16() noexcept : Type::Base(TypeKind::Fractional()) {}
uint32_t Type::Float16::id() const { return variant_id; };
size_t Type::Float16::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::Float16::operator==(const Type::Float16 &rhs) const { return true; }
POLYREGION_EXPORT bool Type::Float16::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::Float16::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Float16>(*this)); }
Type::Any Type::Float16::widen() const { return Any(*this); };

Type::Float32::Float32() noexcept : Type::Base(TypeKind::Fractional()) {}
uint32_t Type::Float32::id() const { return variant_id; };
size_t Type::Float32::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::Float32::operator==(const Type::Float32 &rhs) const { return true; }
POLYREGION_EXPORT bool Type::Float32::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::Float32::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Float32>(*this)); }
Type::Any Type::Float32::widen() const { return Any(*this); };

Type::Float64::Float64() noexcept : Type::Base(TypeKind::Fractional()) {}
uint32_t Type::Float64::id() const { return variant_id; };
size_t Type::Float64::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::Float64::operator==(const Type::Float64 &rhs) const { return true; }
POLYREGION_EXPORT bool Type::Float64::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::Float64::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Float64>(*this)); }
Type::Any Type::Float64::widen() const { return Any(*this); };

Type::IntU8::IntU8() noexcept : Type::Base(TypeKind::Integral()) {}
uint32_t Type::IntU8::id() const { return variant_id; };
size_t Type::IntU8::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::IntU8::operator==(const Type::IntU8 &rhs) const { return true; }
POLYREGION_EXPORT bool Type::IntU8::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::IntU8::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntU8>(*this)); }
Type::Any Type::IntU8::widen() const { return Any(*this); };

Type::IntU16::IntU16() noexcept : Type::Base(TypeKind::Integral()) {}
uint32_t Type::IntU16::id() const { return variant_id; };
size_t Type::IntU16::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::IntU16::operator==(const Type::IntU16 &rhs) const { return true; }
POLYREGION_EXPORT bool Type::IntU16::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::IntU16::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntU16>(*this)); }
Type::Any Type::IntU16::widen() const { return Any(*this); };

Type::IntU32::IntU32() noexcept : Type::Base(TypeKind::Integral()) {}
uint32_t Type::IntU32::id() const { return variant_id; };
size_t Type::IntU32::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::IntU32::operator==(const Type::IntU32 &rhs) const { return true; }
POLYREGION_EXPORT bool Type::IntU32::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::IntU32::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntU32>(*this)); }
Type::Any Type::IntU32::widen() const { return Any(*this); };

Type::IntU64::IntU64() noexcept : Type::Base(TypeKind::Integral()) {}
uint32_t Type::IntU64::id() const { return variant_id; };
size_t Type::IntU64::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::IntU64::operator==(const Type::IntU64 &rhs) const { return true; }
POLYREGION_EXPORT bool Type::IntU64::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::IntU64::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntU64>(*this)); }
Type::Any Type::IntU64::widen() const { return Any(*this); };

Type::IntS8::IntS8() noexcept : Type::Base(TypeKind::Integral()) {}
uint32_t Type::IntS8::id() const { return variant_id; };
size_t Type::IntS8::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::IntS8::operator==(const Type::IntS8 &rhs) const { return true; }
POLYREGION_EXPORT bool Type::IntS8::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::IntS8::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntS8>(*this)); }
Type::Any Type::IntS8::widen() const { return Any(*this); };

Type::IntS16::IntS16() noexcept : Type::Base(TypeKind::Integral()) {}
uint32_t Type::IntS16::id() const { return variant_id; };
size_t Type::IntS16::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::IntS16::operator==(const Type::IntS16 &rhs) const { return true; }
POLYREGION_EXPORT bool Type::IntS16::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::IntS16::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntS16>(*this)); }
Type::Any Type::IntS16::widen() const { return Any(*this); };

Type::IntS32::IntS32() noexcept : Type::Base(TypeKind::Integral()) {}
uint32_t Type::IntS32::id() const { return variant_id; };
size_t Type::IntS32::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::IntS32::operator==(const Type::IntS32 &rhs) const { return true; }
POLYREGION_EXPORT bool Type::IntS32::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::IntS32::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntS32>(*this)); }
Type::Any Type::IntS32::widen() const { return Any(*this); };

Type::IntS64::IntS64() noexcept : Type::Base(TypeKind::Integral()) {}
uint32_t Type::IntS64::id() const { return variant_id; };
size_t Type::IntS64::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::IntS64::operator==(const Type::IntS64 &rhs) const { return true; }
POLYREGION_EXPORT bool Type::IntS64::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::IntS64::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntS64>(*this)); }
Type::Any Type::IntS64::widen() const { return Any(*this); };

Type::Nothing::Nothing() noexcept : Type::Base(TypeKind::None()) {}
uint32_t Type::Nothing::id() const { return variant_id; };
size_t Type::Nothing::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::Nothing::operator==(const Type::Nothing &rhs) const { return true; }
POLYREGION_EXPORT bool Type::Nothing::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::Nothing::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Nothing>(*this)); }
Type::Any Type::Nothing::widen() const { return Any(*this); };

Type::Unit0::Unit0() noexcept : Type::Base(TypeKind::None()) {}
uint32_t Type::Unit0::id() const { return variant_id; };
size_t Type::Unit0::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::Unit0::operator==(const Type::Unit0 &rhs) const { return true; }
POLYREGION_EXPORT bool Type::Unit0::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::Unit0::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Unit0>(*this)); }
Type::Any Type::Unit0::widen() const { return Any(*this); };

Type::Bool1::Bool1() noexcept : Type::Base(TypeKind::Integral()) {}
uint32_t Type::Bool1::id() const { return variant_id; };
size_t Type::Bool1::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Type::Bool1::operator==(const Type::Bool1 &rhs) const { return true; }
POLYREGION_EXPORT bool Type::Bool1::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Type::Bool1::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Bool1>(*this)); }
Type::Any Type::Bool1::widen() const { return Any(*this); };

Type::Struct::Struct(Sym name, std::vector<Type::Any> args) noexcept
    : Type::Base(TypeKind::Ref()), name(std::move(name)), args(std::move(args)) {}
uint32_t Type::Struct::id() const { return variant_id; };
size_t Type::Struct::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(args)>()(args) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Type::Struct Type::Struct::withName(const Sym &v_) const { return Type::Struct(v_, args); }
Type::Struct Type::Struct::withArgs(const std::vector<Type::Any> &v_) const { return Type::Struct(name, v_); }
POLYREGION_EXPORT bool Type::Struct::operator==(const Type::Struct &rhs) const {
  return (this->name == rhs.name)
         && std::equal(this->args.begin(), this->args.end(), rhs.args.begin(), rhs.args.end(), [](auto &&l, auto &&r) { return l == r; });
}
POLYREGION_EXPORT bool Type::Struct::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Type::Struct &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Type::Struct::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Struct>(*this)); }
Type::Any Type::Struct::widen() const { return Any(*this); };

Type::Ptr::Ptr(Type::Any comp, TypeSpace::Any space) noexcept
    : Type::Base(TypeKind::Ref()), comp(std::move(comp)), space(std::move(space)) {}
uint32_t Type::Ptr::id() const { return variant_id; };
size_t Type::Ptr::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(comp)>()(comp) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(space)>()(space) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Type::Ptr Type::Ptr::withComp(const Type::Any &v_) const { return Type::Ptr(v_, space); }
Type::Ptr Type::Ptr::withSpace(const TypeSpace::Any &v_) const { return Type::Ptr(comp, v_); }
POLYREGION_EXPORT bool Type::Ptr::operator==(const Type::Ptr &rhs) const { return (this->comp == rhs.comp) && (this->space == rhs.space); }
POLYREGION_EXPORT bool Type::Ptr::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Type::Ptr &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Type::Ptr::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Ptr>(*this)); }
Type::Any Type::Ptr::widen() const { return Any(*this); };

Type::Arr::Arr(Type::Any comp, int32_t length, TypeSpace::Any space) noexcept
    : Type::Base(TypeKind::Ref()), comp(std::move(comp)), length(length), space(std::move(space)) {}
uint32_t Type::Arr::id() const { return variant_id; };
size_t Type::Arr::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(comp)>()(comp) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(length)>()(length) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(space)>()(space) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Type::Arr Type::Arr::withComp(const Type::Any &v_) const { return Type::Arr(v_, length, space); }
Type::Arr Type::Arr::withLength(const int32_t &v_) const { return Type::Arr(comp, v_, space); }
Type::Arr Type::Arr::withSpace(const TypeSpace::Any &v_) const { return Type::Arr(comp, length, v_); }
POLYREGION_EXPORT bool Type::Arr::operator==(const Type::Arr &rhs) const {
  return (this->comp == rhs.comp) && (this->length == rhs.length) && (this->space == rhs.space);
}
POLYREGION_EXPORT bool Type::Arr::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Type::Arr &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Type::Arr::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Arr>(*this)); }
Type::Any Type::Arr::widen() const { return Any(*this); };

Type::Var::Var(std::string name, std::optional<int32_t> exactSizeInBytes) noexcept
    : Type::Base(TypeKind::None()), name(std::move(name)), exactSizeInBytes(exactSizeInBytes) {}
uint32_t Type::Var::id() const { return variant_id; };
size_t Type::Var::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(exactSizeInBytes)>()(exactSizeInBytes) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Type::Var Type::Var::withName(const std::string &v_) const { return Type::Var(v_, exactSizeInBytes); }
Type::Var Type::Var::withExactSizeInBytes(const std::optional<int32_t> &v_) const { return Type::Var(name, v_); }
POLYREGION_EXPORT bool Type::Var::operator==(const Type::Var &rhs) const {
  return (this->name == rhs.name) && (this->exactSizeInBytes == rhs.exactSizeInBytes);
}
POLYREGION_EXPORT bool Type::Var::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Type::Var &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Type::Var::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Var>(*this)); }
Type::Any Type::Var::widen() const { return Any(*this); };

Type::Exec::Exec(std::vector<Type::Var> tpeVars, std::vector<Type::Any> args, Type::Any rtn) noexcept
    : Type::Base(TypeKind::None()), tpeVars(std::move(tpeVars)), args(std::move(args)), rtn(std::move(rtn)) {}
uint32_t Type::Exec::id() const { return variant_id; };
size_t Type::Exec::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(tpeVars)>()(tpeVars) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(args)>()(args) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Type::Exec Type::Exec::withTpeVars(const std::vector<Type::Var> &v_) const { return Type::Exec(v_, args, rtn); }
Type::Exec Type::Exec::withArgs(const std::vector<Type::Any> &v_) const { return Type::Exec(tpeVars, v_, rtn); }
Type::Exec Type::Exec::withRtn(const Type::Any &v_) const { return Type::Exec(tpeVars, args, v_); }
POLYREGION_EXPORT bool Type::Exec::operator==(const Type::Exec &rhs) const {
  return (this->tpeVars == rhs.tpeVars)
         && std::equal(this->args.begin(), this->args.end(), rhs.args.begin(), rhs.args.end(), [](auto &&l, auto &&r) { return l == r; })
         && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Type::Exec::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Type::Exec &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Type::Exec::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Exec>(*this)); }
Type::Any Type::Exec::widen() const { return Any(*this); };

Type::FnRef::FnRef(Sym name) noexcept : Type::Base(TypeKind::None()), name(std::move(name)) {}
uint32_t Type::FnRef::id() const { return variant_id; };
size_t Type::FnRef::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Type::FnRef Type::FnRef::withName(const Sym &v_) const { return Type::FnRef(v_); }
POLYREGION_EXPORT bool Type::FnRef::operator==(const Type::FnRef &rhs) const { return (this->name == rhs.name); }
POLYREGION_EXPORT bool Type::FnRef::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Type::FnRef &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Type::FnRef::operator Type::Any() const { return std::static_pointer_cast<Base>(std::make_shared<FnRef>(*this)); }
Type::Any Type::FnRef::widen() const { return Any(*this); };

PathStep::Base::Base() = default;
uint32_t PathStep::Any::id() const { return _v->id(); }
size_t PathStep::Any::hash_code() const { return _v->hash_code(); }
bool PathStep::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool PathStep::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool PathStep::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

PathStep::Field::Field(std::string name) noexcept : name(std::move(name)) {}
uint32_t PathStep::Field::id() const { return variant_id; };
size_t PathStep::Field::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
PathStep::Field PathStep::Field::withName(const std::string &v_) const { return PathStep::Field(v_); }
POLYREGION_EXPORT bool PathStep::Field::operator==(const PathStep::Field &rhs) const { return (this->name == rhs.name); }
POLYREGION_EXPORT bool PathStep::Field::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const PathStep::Field &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool PathStep::Field::operator<(const PathStep::Field &rhs) const { return false; }
POLYREGION_EXPORT bool PathStep::Field::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
PathStep::Field::operator PathStep::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Field>(*this)); }
PathStep::Any PathStep::Field::widen() const { return Any(*this); };

PathStep::Deref::Deref() = default;
uint32_t PathStep::Deref::id() const { return variant_id; };
size_t PathStep::Deref::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool PathStep::Deref::operator==(const PathStep::Deref &rhs) const { return true; }
POLYREGION_EXPORT bool PathStep::Deref::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool PathStep::Deref::operator<(const PathStep::Deref &rhs) const { return false; }
POLYREGION_EXPORT bool PathStep::Deref::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
PathStep::Deref::operator PathStep::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Deref>(*this)); }
PathStep::Any PathStep::Deref::widen() const { return Any(*this); };

PathStep::Index::Index(int32_t idx) noexcept : idx(idx) {}
uint32_t PathStep::Index::id() const { return variant_id; };
size_t PathStep::Index::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(idx)>()(idx) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
PathStep::Index PathStep::Index::withIdx(const int32_t &v_) const { return PathStep::Index(v_); }
POLYREGION_EXPORT bool PathStep::Index::operator==(const PathStep::Index &rhs) const { return (this->idx == rhs.idx); }
POLYREGION_EXPORT bool PathStep::Index::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const PathStep::Index &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool PathStep::Index::operator<(const PathStep::Index &rhs) const { return false; }
POLYREGION_EXPORT bool PathStep::Index::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
PathStep::Index::operator PathStep::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Index>(*this)); }
PathStep::Any PathStep::Index::widen() const { return Any(*this); };

PathStep::IndexDyn::IndexDyn(Term::Any idx) noexcept : idx(std::move(idx)) {}
uint32_t PathStep::IndexDyn::id() const { return variant_id; };
size_t PathStep::IndexDyn::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(idx)>()(idx) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
PathStep::IndexDyn PathStep::IndexDyn::withIdx(const Term::Any &v_) const { return PathStep::IndexDyn(v_); }
POLYREGION_EXPORT bool PathStep::IndexDyn::operator==(const PathStep::IndexDyn &rhs) const { return (this->idx == rhs.idx); }
POLYREGION_EXPORT bool PathStep::IndexDyn::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const PathStep::IndexDyn &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool PathStep::IndexDyn::operator<(const PathStep::IndexDyn &rhs) const { return false; }
POLYREGION_EXPORT bool PathStep::IndexDyn::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
PathStep::IndexDyn::operator PathStep::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IndexDyn>(*this)); }
PathStep::Any PathStep::IndexDyn::widen() const { return Any(*this); };

Region::Base::Base() = default;
uint32_t Region::Any::id() const { return _v->id(); }
size_t Region::Any::hash_code() const { return _v->hash_code(); }
bool Region::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool Region::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool Region::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

Region::Rooted::Rooted(Named root) noexcept : root(std::move(root)) {}
uint32_t Region::Rooted::id() const { return variant_id; };
size_t Region::Rooted::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(root)>()(root) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Region::Rooted Region::Rooted::withRoot(const Named &v_) const { return Region::Rooted(v_); }
POLYREGION_EXPORT bool Region::Rooted::operator==(const Region::Rooted &rhs) const { return (this->root == rhs.root); }
POLYREGION_EXPORT bool Region::Rooted::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Region::Rooted &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool Region::Rooted::operator<(const Region::Rooted &rhs) const { return false; }
POLYREGION_EXPORT bool Region::Rooted::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Region::Rooted::operator Region::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Rooted>(*this)); }
Region::Any Region::Rooted::widen() const { return Any(*this); };

Region::Opaque::Opaque() = default;
uint32_t Region::Opaque::id() const { return variant_id; };
size_t Region::Opaque::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Region::Opaque::operator==(const Region::Opaque &rhs) const { return true; }
POLYREGION_EXPORT bool Region::Opaque::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool Region::Opaque::operator<(const Region::Opaque &rhs) const { return false; }
POLYREGION_EXPORT bool Region::Opaque::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Region::Opaque::operator Region::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Opaque>(*this)); }
Region::Any Region::Opaque::widen() const { return Any(*this); };

Term::Base::Base(Type::Any tpe) noexcept : tpe(std::move(tpe)) {}
uint32_t Term::Any::id() const { return _v->id(); }
size_t Term::Any::hash_code() const { return _v->hash_code(); }
Type::Any Term::Any::tpe() const { return _v->tpe; }
bool Term::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool Term::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }

Term::Float16Const::Float16Const(float value) noexcept : Term::Base(Type::Float16()), value(value) {}
uint32_t Term::Float16Const::id() const { return variant_id; };
size_t Term::Float16Const::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::Float16Const Term::Float16Const::withValue(const float &v_) const { return Term::Float16Const(v_); }
POLYREGION_EXPORT bool Term::Float16Const::operator==(const Term::Float16Const &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Term::Float16Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::Float16Const &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::Float16Const::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Float16Const>(*this)); }
Term::Any Term::Float16Const::widen() const { return Any(*this); };

Term::Float32Const::Float32Const(float value) noexcept : Term::Base(Type::Float32()), value(value) {}
uint32_t Term::Float32Const::id() const { return variant_id; };
size_t Term::Float32Const::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::Float32Const Term::Float32Const::withValue(const float &v_) const { return Term::Float32Const(v_); }
POLYREGION_EXPORT bool Term::Float32Const::operator==(const Term::Float32Const &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Term::Float32Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::Float32Const &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::Float32Const::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Float32Const>(*this)); }
Term::Any Term::Float32Const::widen() const { return Any(*this); };

Term::Float64Const::Float64Const(double value) noexcept : Term::Base(Type::Float64()), value(value) {}
uint32_t Term::Float64Const::id() const { return variant_id; };
size_t Term::Float64Const::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::Float64Const Term::Float64Const::withValue(const double &v_) const { return Term::Float64Const(v_); }
POLYREGION_EXPORT bool Term::Float64Const::operator==(const Term::Float64Const &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Term::Float64Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::Float64Const &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::Float64Const::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Float64Const>(*this)); }
Term::Any Term::Float64Const::widen() const { return Any(*this); };

Term::IntU8Const::IntU8Const(int8_t value) noexcept : Term::Base(Type::IntU8()), value(value) {}
uint32_t Term::IntU8Const::id() const { return variant_id; };
size_t Term::IntU8Const::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::IntU8Const Term::IntU8Const::withValue(const int8_t &v_) const { return Term::IntU8Const(v_); }
POLYREGION_EXPORT bool Term::IntU8Const::operator==(const Term::IntU8Const &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Term::IntU8Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::IntU8Const &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::IntU8Const::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntU8Const>(*this)); }
Term::Any Term::IntU8Const::widen() const { return Any(*this); };

Term::IntU16Const::IntU16Const(uint16_t value) noexcept : Term::Base(Type::IntU16()), value(value) {}
uint32_t Term::IntU16Const::id() const { return variant_id; };
size_t Term::IntU16Const::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::IntU16Const Term::IntU16Const::withValue(const uint16_t &v_) const { return Term::IntU16Const(v_); }
POLYREGION_EXPORT bool Term::IntU16Const::operator==(const Term::IntU16Const &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Term::IntU16Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::IntU16Const &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::IntU16Const::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntU16Const>(*this)); }
Term::Any Term::IntU16Const::widen() const { return Any(*this); };

Term::IntU32Const::IntU32Const(int32_t value) noexcept : Term::Base(Type::IntU32()), value(value) {}
uint32_t Term::IntU32Const::id() const { return variant_id; };
size_t Term::IntU32Const::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::IntU32Const Term::IntU32Const::withValue(const int32_t &v_) const { return Term::IntU32Const(v_); }
POLYREGION_EXPORT bool Term::IntU32Const::operator==(const Term::IntU32Const &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Term::IntU32Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::IntU32Const &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::IntU32Const::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntU32Const>(*this)); }
Term::Any Term::IntU32Const::widen() const { return Any(*this); };

Term::IntU64Const::IntU64Const(int64_t value) noexcept : Term::Base(Type::IntU64()), value(value) {}
uint32_t Term::IntU64Const::id() const { return variant_id; };
size_t Term::IntU64Const::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::IntU64Const Term::IntU64Const::withValue(const int64_t &v_) const { return Term::IntU64Const(v_); }
POLYREGION_EXPORT bool Term::IntU64Const::operator==(const Term::IntU64Const &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Term::IntU64Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::IntU64Const &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::IntU64Const::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntU64Const>(*this)); }
Term::Any Term::IntU64Const::widen() const { return Any(*this); };

Term::IntS8Const::IntS8Const(int8_t value) noexcept : Term::Base(Type::IntS8()), value(value) {}
uint32_t Term::IntS8Const::id() const { return variant_id; };
size_t Term::IntS8Const::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::IntS8Const Term::IntS8Const::withValue(const int8_t &v_) const { return Term::IntS8Const(v_); }
POLYREGION_EXPORT bool Term::IntS8Const::operator==(const Term::IntS8Const &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Term::IntS8Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::IntS8Const &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::IntS8Const::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntS8Const>(*this)); }
Term::Any Term::IntS8Const::widen() const { return Any(*this); };

Term::IntS16Const::IntS16Const(int16_t value) noexcept : Term::Base(Type::IntS16()), value(value) {}
uint32_t Term::IntS16Const::id() const { return variant_id; };
size_t Term::IntS16Const::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::IntS16Const Term::IntS16Const::withValue(const int16_t &v_) const { return Term::IntS16Const(v_); }
POLYREGION_EXPORT bool Term::IntS16Const::operator==(const Term::IntS16Const &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Term::IntS16Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::IntS16Const &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::IntS16Const::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntS16Const>(*this)); }
Term::Any Term::IntS16Const::widen() const { return Any(*this); };

Term::IntS32Const::IntS32Const(int32_t value) noexcept : Term::Base(Type::IntS32()), value(value) {}
uint32_t Term::IntS32Const::id() const { return variant_id; };
size_t Term::IntS32Const::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::IntS32Const Term::IntS32Const::withValue(const int32_t &v_) const { return Term::IntS32Const(v_); }
POLYREGION_EXPORT bool Term::IntS32Const::operator==(const Term::IntS32Const &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Term::IntS32Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::IntS32Const &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::IntS32Const::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntS32Const>(*this)); }
Term::Any Term::IntS32Const::widen() const { return Any(*this); };

Term::IntS64Const::IntS64Const(int64_t value) noexcept : Term::Base(Type::IntS64()), value(value) {}
uint32_t Term::IntS64Const::id() const { return variant_id; };
size_t Term::IntS64Const::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::IntS64Const Term::IntS64Const::withValue(const int64_t &v_) const { return Term::IntS64Const(v_); }
POLYREGION_EXPORT bool Term::IntS64Const::operator==(const Term::IntS64Const &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Term::IntS64Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::IntS64Const &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::IntS64Const::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntS64Const>(*this)); }
Term::Any Term::IntS64Const::widen() const { return Any(*this); };

Term::Unit0Const::Unit0Const() noexcept : Term::Base(Type::Unit0()) {}
uint32_t Term::Unit0Const::id() const { return variant_id; };
size_t Term::Unit0Const::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Term::Unit0Const::operator==(const Term::Unit0Const &rhs) const { return true; }
POLYREGION_EXPORT bool Term::Unit0Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Term::Unit0Const::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Unit0Const>(*this)); }
Term::Any Term::Unit0Const::widen() const { return Any(*this); };

Term::Bool1Const::Bool1Const(bool value) noexcept : Term::Base(Type::Bool1()), value(value) {}
uint32_t Term::Bool1Const::id() const { return variant_id; };
size_t Term::Bool1Const::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::Bool1Const Term::Bool1Const::withValue(const bool &v_) const { return Term::Bool1Const(v_); }
POLYREGION_EXPORT bool Term::Bool1Const::operator==(const Term::Bool1Const &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Term::Bool1Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::Bool1Const &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::Bool1Const::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Bool1Const>(*this)); }
Term::Any Term::Bool1Const::widen() const { return Any(*this); };

Term::NullPtrConst::NullPtrConst(Type::Any comp, TypeSpace::Any space, Region::Any region) noexcept
    : Term::Base(Type::Ptr(comp, space)), comp(std::move(comp)), space(std::move(space)), region(std::move(region)) {}
uint32_t Term::NullPtrConst::id() const { return variant_id; };
size_t Term::NullPtrConst::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(comp)>()(comp) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(space)>()(space) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(region)>()(region) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Term::NullPtrConst Term::NullPtrConst::withComp(const Type::Any &v_) const { return Term::NullPtrConst(v_, space, region); }
Term::NullPtrConst Term::NullPtrConst::withSpace(const TypeSpace::Any &v_) const { return Term::NullPtrConst(comp, v_, region); }
Term::NullPtrConst Term::NullPtrConst::withRegion(const Region::Any &v_) const { return Term::NullPtrConst(comp, space, v_); }
POLYREGION_EXPORT bool Term::NullPtrConst::operator==(const Term::NullPtrConst &rhs) const {
  return (this->comp == rhs.comp) && (this->space == rhs.space) && (this->region == rhs.region);
}
POLYREGION_EXPORT bool Term::NullPtrConst::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::NullPtrConst &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::NullPtrConst::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<NullPtrConst>(*this)); }
Term::Any Term::NullPtrConst::widen() const { return Any(*this); };

Term::StringConst::StringConst(std::string value) noexcept
    : Term::Base(Type::Ptr(Type::IntS8(), TypeSpace::Constant())), value(std::move(value)) {}
uint32_t Term::StringConst::id() const { return variant_id; };
size_t Term::StringConst::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::StringConst Term::StringConst::withValue(const std::string &v_) const { return Term::StringConst(v_); }
POLYREGION_EXPORT bool Term::StringConst::operator==(const Term::StringConst &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Term::StringConst::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::StringConst &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::StringConst::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<StringConst>(*this)); }
Term::Any Term::StringConst::widen() const { return Any(*this); };

Term::Poison::Poison(Type::Any t) noexcept : Term::Base(t), t(std::move(t)) {}
uint32_t Term::Poison::id() const { return variant_id; };
size_t Term::Poison::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(t)>()(t) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::Poison Term::Poison::withT(const Type::Any &v_) const { return Term::Poison(v_); }
POLYREGION_EXPORT bool Term::Poison::operator==(const Term::Poison &rhs) const { return (this->t == rhs.t); }
POLYREGION_EXPORT bool Term::Poison::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::Poison &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::Poison::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Poison>(*this)); }
Term::Any Term::Poison::widen() const { return Any(*this); };

Term::Defer::Defer(Type::Any t) noexcept : Term::Base(t), t(std::move(t)) {}
uint32_t Term::Defer::id() const { return variant_id; };
size_t Term::Defer::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(t)>()(t) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Term::Defer Term::Defer::withT(const Type::Any &v_) const { return Term::Defer(v_); }
POLYREGION_EXPORT bool Term::Defer::operator==(const Term::Defer &rhs) const { return (this->t == rhs.t); }
POLYREGION_EXPORT bool Term::Defer::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::Defer &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::Defer::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Defer>(*this)); }
Term::Any Term::Defer::widen() const { return Any(*this); };

Term::Select::Select(Named root, std::vector<PathStep::Any> steps, Type::Any tpe) noexcept
    : Term::Base(tpe), root(std::move(root)), steps(std::move(steps)), tpe(std::move(tpe)) {}
uint32_t Term::Select::id() const { return variant_id; };
size_t Term::Select::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(root)>()(root) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(steps)>()(steps) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(tpe)>()(tpe) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Term::Select Term::Select::withRoot(const Named &v_) const { return Term::Select(v_, steps, tpe); }
Term::Select Term::Select::withSteps(const std::vector<PathStep::Any> &v_) const { return Term::Select(root, v_, tpe); }
Term::Select Term::Select::withTpe(const Type::Any &v_) const { return Term::Select(root, steps, v_); }
POLYREGION_EXPORT bool Term::Select::operator==(const Term::Select &rhs) const {
  return (this->root == rhs.root)
         && std::equal(this->steps.begin(), this->steps.end(), rhs.steps.begin(), rhs.steps.end(),
                       [](auto &&l, auto &&r) { return l == r; })
         && (this->tpe == rhs.tpe);
}
POLYREGION_EXPORT bool Term::Select::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Term::Select &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Term::Select::operator Term::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Select>(*this)); }
Term::Any Term::Select::widen() const { return Any(*this); };

Expr::Base::Base(Type::Any tpe) noexcept : tpe(std::move(tpe)) {}
uint32_t Expr::Any::id() const { return _v->id(); }
size_t Expr::Any::hash_code() const { return _v->hash_code(); }
Type::Any Expr::Any::tpe() const { return _v->tpe; }
bool Expr::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool Expr::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }

Expr::Alias::Alias(Term::Any ref) noexcept : Expr::Base(ref.tpe()), ref(std::move(ref)) {}
uint32_t Expr::Alias::id() const { return variant_id; };
size_t Expr::Alias::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(ref)>()(ref) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Expr::Alias Expr::Alias::withRef(const Term::Any &v_) const { return Expr::Alias(v_); }
POLYREGION_EXPORT bool Expr::Alias::operator==(const Expr::Alias &rhs) const { return (this->ref == rhs.ref); }
POLYREGION_EXPORT bool Expr::Alias::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Expr::Alias &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Expr::Alias::operator Expr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Alias>(*this)); }
Expr::Any Expr::Alias::widen() const { return Any(*this); };

Expr::SpecOp::SpecOp(Spec::Any op) noexcept : Expr::Base(op.tpe()), op(std::move(op)) {}
uint32_t Expr::SpecOp::id() const { return variant_id; };
size_t Expr::SpecOp::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(op)>()(op) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Expr::SpecOp Expr::SpecOp::withOp(const Spec::Any &v_) const { return Expr::SpecOp(v_); }
POLYREGION_EXPORT bool Expr::SpecOp::operator==(const Expr::SpecOp &rhs) const { return (this->op == rhs.op); }
POLYREGION_EXPORT bool Expr::SpecOp::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Expr::SpecOp &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Expr::SpecOp::operator Expr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<SpecOp>(*this)); }
Expr::Any Expr::SpecOp::widen() const { return Any(*this); };

Expr::MathOp::MathOp(Math::Any op) noexcept : Expr::Base(op.tpe()), op(std::move(op)) {}
uint32_t Expr::MathOp::id() const { return variant_id; };
size_t Expr::MathOp::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(op)>()(op) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Expr::MathOp Expr::MathOp::withOp(const Math::Any &v_) const { return Expr::MathOp(v_); }
POLYREGION_EXPORT bool Expr::MathOp::operator==(const Expr::MathOp &rhs) const { return (this->op == rhs.op); }
POLYREGION_EXPORT bool Expr::MathOp::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Expr::MathOp &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Expr::MathOp::operator Expr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<MathOp>(*this)); }
Expr::Any Expr::MathOp::widen() const { return Any(*this); };

Expr::IntrOp::IntrOp(Intr::Any op) noexcept : Expr::Base(op.tpe()), op(std::move(op)) {}
uint32_t Expr::IntrOp::id() const { return variant_id; };
size_t Expr::IntrOp::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(op)>()(op) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Expr::IntrOp Expr::IntrOp::withOp(const Intr::Any &v_) const { return Expr::IntrOp(v_); }
POLYREGION_EXPORT bool Expr::IntrOp::operator==(const Expr::IntrOp &rhs) const { return (this->op == rhs.op); }
POLYREGION_EXPORT bool Expr::IntrOp::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Expr::IntrOp &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Expr::IntrOp::operator Expr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<IntrOp>(*this)); }
Expr::Any Expr::IntrOp::widen() const { return Any(*this); };

Expr::Cast::Cast(Term::Any from, Type::Any as) noexcept : Expr::Base(as), from(std::move(from)), as(std::move(as)) {}
uint32_t Expr::Cast::id() const { return variant_id; };
size_t Expr::Cast::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(from)>()(from) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(as)>()(as) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Expr::Cast Expr::Cast::withFrom(const Term::Any &v_) const { return Expr::Cast(v_, as); }
Expr::Cast Expr::Cast::withAs(const Type::Any &v_) const { return Expr::Cast(from, v_); }
POLYREGION_EXPORT bool Expr::Cast::operator==(const Expr::Cast &rhs) const { return (this->from == rhs.from) && (this->as == rhs.as); }
POLYREGION_EXPORT bool Expr::Cast::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Expr::Cast &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Expr::Cast::operator Expr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Cast>(*this)); }
Expr::Any Expr::Cast::widen() const { return Any(*this); };

Expr::BitCast::BitCast(Term::Any from, Type::Any as) noexcept : Expr::Base(as), from(std::move(from)), as(std::move(as)) {}
uint32_t Expr::BitCast::id() const { return variant_id; };
size_t Expr::BitCast::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(from)>()(from) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(as)>()(as) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Expr::BitCast Expr::BitCast::withFrom(const Term::Any &v_) const { return Expr::BitCast(v_, as); }
Expr::BitCast Expr::BitCast::withAs(const Type::Any &v_) const { return Expr::BitCast(from, v_); }
POLYREGION_EXPORT bool Expr::BitCast::operator==(const Expr::BitCast &rhs) const {
  return (this->from == rhs.from) && (this->as == rhs.as);
}
POLYREGION_EXPORT bool Expr::BitCast::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Expr::BitCast &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Expr::BitCast::operator Expr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<BitCast>(*this)); }
Expr::Any Expr::BitCast::widen() const { return Any(*this); };

Expr::Index::Index(Term::Any lhs, Term::Any idx, Type::Any comp) noexcept
    : Expr::Base(comp), lhs(std::move(lhs)), idx(std::move(idx)), comp(std::move(comp)) {}
uint32_t Expr::Index::id() const { return variant_id; };
size_t Expr::Index::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(lhs)>()(lhs) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(idx)>()(idx) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(comp)>()(comp) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Expr::Index Expr::Index::withLhs(const Term::Any &v_) const { return Expr::Index(v_, idx, comp); }
Expr::Index Expr::Index::withIdx(const Term::Any &v_) const { return Expr::Index(lhs, v_, comp); }
Expr::Index Expr::Index::withComp(const Type::Any &v_) const { return Expr::Index(lhs, idx, v_); }
POLYREGION_EXPORT bool Expr::Index::operator==(const Expr::Index &rhs) const {
  return (this->lhs == rhs.lhs) && (this->idx == rhs.idx) && (this->comp == rhs.comp);
}
POLYREGION_EXPORT bool Expr::Index::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Expr::Index &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Expr::Index::operator Expr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Index>(*this)); }
Expr::Any Expr::Index::widen() const { return Any(*this); };

Expr::RefTo::RefTo(Term::Any lhs, std::optional<Term::Any> idx, Type::Any comp, TypeSpace::Any space, Region::Any region) noexcept
    : Expr::Base(Type::Ptr(comp, space)), lhs(std::move(lhs)), idx(std::move(idx)), comp(std::move(comp)), space(std::move(space)),
      region(std::move(region)) {}
uint32_t Expr::RefTo::id() const { return variant_id; };
size_t Expr::RefTo::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(lhs)>()(lhs) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(idx)>()(idx) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(comp)>()(comp) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(space)>()(space) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(region)>()(region) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Expr::RefTo Expr::RefTo::withLhs(const Term::Any &v_) const { return Expr::RefTo(v_, idx, comp, space, region); }
Expr::RefTo Expr::RefTo::withIdx(const std::optional<Term::Any> &v_) const { return Expr::RefTo(lhs, v_, comp, space, region); }
Expr::RefTo Expr::RefTo::withComp(const Type::Any &v_) const { return Expr::RefTo(lhs, idx, v_, space, region); }
Expr::RefTo Expr::RefTo::withSpace(const TypeSpace::Any &v_) const { return Expr::RefTo(lhs, idx, comp, v_, region); }
Expr::RefTo Expr::RefTo::withRegion(const Region::Any &v_) const { return Expr::RefTo(lhs, idx, comp, space, v_); }
POLYREGION_EXPORT bool Expr::RefTo::operator==(const Expr::RefTo &rhs) const {
  return (this->lhs == rhs.lhs) && ((!this->idx && !rhs.idx) || (this->idx && rhs.idx && *this->idx == *rhs.idx))
         && (this->comp == rhs.comp) && (this->space == rhs.space) && (this->region == rhs.region);
}
POLYREGION_EXPORT bool Expr::RefTo::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Expr::RefTo &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Expr::RefTo::operator Expr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<RefTo>(*this)); }
Expr::Any Expr::RefTo::widen() const { return Any(*this); };

Expr::Alloc::Alloc(Type::Any comp, Term::Any size, TypeSpace::Any space, Region::Any region) noexcept
    : Expr::Base(Type::Ptr(comp, space)), comp(std::move(comp)), size(std::move(size)), space(std::move(space)), region(std::move(region)) {
}
uint32_t Expr::Alloc::id() const { return variant_id; };
size_t Expr::Alloc::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(comp)>()(comp) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(size)>()(size) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(space)>()(space) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(region)>()(region) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Expr::Alloc Expr::Alloc::withComp(const Type::Any &v_) const { return Expr::Alloc(v_, size, space, region); }
Expr::Alloc Expr::Alloc::withSize(const Term::Any &v_) const { return Expr::Alloc(comp, v_, space, region); }
Expr::Alloc Expr::Alloc::withSpace(const TypeSpace::Any &v_) const { return Expr::Alloc(comp, size, v_, region); }
Expr::Alloc Expr::Alloc::withRegion(const Region::Any &v_) const { return Expr::Alloc(comp, size, space, v_); }
POLYREGION_EXPORT bool Expr::Alloc::operator==(const Expr::Alloc &rhs) const {
  return (this->comp == rhs.comp) && (this->size == rhs.size) && (this->space == rhs.space) && (this->region == rhs.region);
}
POLYREGION_EXPORT bool Expr::Alloc::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Expr::Alloc &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Expr::Alloc::operator Expr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Alloc>(*this)); }
Expr::Any Expr::Alloc::widen() const { return Any(*this); };

Expr::Invoke::Invoke(Type::Any callee, std::vector<Type::Any> tpeArgs, std::optional<Term::Any> receiver, std::vector<Term::Any> args,
                     Type::Any rtn) noexcept
    : Expr::Base(rtn), callee(std::move(callee)), tpeArgs(std::move(tpeArgs)), receiver(std::move(receiver)), args(std::move(args)),
      rtn(std::move(rtn)) {}
uint32_t Expr::Invoke::id() const { return variant_id; };
size_t Expr::Invoke::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(callee)>()(callee) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(tpeArgs)>()(tpeArgs) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(receiver)>()(receiver) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(args)>()(args) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Expr::Invoke Expr::Invoke::withCallee(const Type::Any &v_) const { return Expr::Invoke(v_, tpeArgs, receiver, args, rtn); }
Expr::Invoke Expr::Invoke::withTpeArgs(const std::vector<Type::Any> &v_) const { return Expr::Invoke(callee, v_, receiver, args, rtn); }
Expr::Invoke Expr::Invoke::withReceiver(const std::optional<Term::Any> &v_) const { return Expr::Invoke(callee, tpeArgs, v_, args, rtn); }
Expr::Invoke Expr::Invoke::withArgs(const std::vector<Term::Any> &v_) const { return Expr::Invoke(callee, tpeArgs, receiver, v_, rtn); }
Expr::Invoke Expr::Invoke::withRtn(const Type::Any &v_) const { return Expr::Invoke(callee, tpeArgs, receiver, args, v_); }
POLYREGION_EXPORT bool Expr::Invoke::operator==(const Expr::Invoke &rhs) const {
  return (this->callee == rhs.callee)
         && std::equal(this->tpeArgs.begin(), this->tpeArgs.end(), rhs.tpeArgs.begin(), rhs.tpeArgs.end(),
                       [](auto &&l, auto &&r) { return l == r; })
         && ((!this->receiver && !rhs.receiver) || (this->receiver && rhs.receiver && *this->receiver == *rhs.receiver))
         && std::equal(this->args.begin(), this->args.end(), rhs.args.begin(), rhs.args.end(), [](auto &&l, auto &&r) { return l == r; })
         && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Expr::Invoke::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Expr::Invoke &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Expr::Invoke::operator Expr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Invoke>(*this)); }
Expr::Any Expr::Invoke::widen() const { return Any(*this); };

Expr::ForeignCall::ForeignCall(std::string name, std::vector<Term::Any> args, Type::Any rtn) noexcept
    : Expr::Base(rtn), name(std::move(name)), args(std::move(args)), rtn(std::move(rtn)) {}
uint32_t Expr::ForeignCall::id() const { return variant_id; };
size_t Expr::ForeignCall::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(args)>()(args) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Expr::ForeignCall Expr::ForeignCall::withName(const std::string &v_) const { return Expr::ForeignCall(v_, args, rtn); }
Expr::ForeignCall Expr::ForeignCall::withArgs(const std::vector<Term::Any> &v_) const { return Expr::ForeignCall(name, v_, rtn); }
Expr::ForeignCall Expr::ForeignCall::withRtn(const Type::Any &v_) const { return Expr::ForeignCall(name, args, v_); }
POLYREGION_EXPORT bool Expr::ForeignCall::operator==(const Expr::ForeignCall &rhs) const {
  return (this->name == rhs.name)
         && std::equal(this->args.begin(), this->args.end(), rhs.args.begin(), rhs.args.end(), [](auto &&l, auto &&r) { return l == r; })
         && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Expr::ForeignCall::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Expr::ForeignCall &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Expr::ForeignCall::operator Expr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<ForeignCall>(*this)); }
Expr::Any Expr::ForeignCall::widen() const { return Any(*this); };

Expr::OffsetOf::OffsetOf(Type::Any structTpe, std::string field) noexcept
    : Expr::Base(Type::IntU64()), structTpe(std::move(structTpe)), field(std::move(field)) {}
uint32_t Expr::OffsetOf::id() const { return variant_id; };
size_t Expr::OffsetOf::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(structTpe)>()(structTpe) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(field)>()(field) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Expr::OffsetOf Expr::OffsetOf::withStructTpe(const Type::Any &v_) const { return Expr::OffsetOf(v_, field); }
Expr::OffsetOf Expr::OffsetOf::withField(const std::string &v_) const { return Expr::OffsetOf(structTpe, v_); }
POLYREGION_EXPORT bool Expr::OffsetOf::operator==(const Expr::OffsetOf &rhs) const {
  return (this->structTpe == rhs.structTpe) && (this->field == rhs.field);
}
POLYREGION_EXPORT bool Expr::OffsetOf::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Expr::OffsetOf &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Expr::OffsetOf::operator Expr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<OffsetOf>(*this)); }
Expr::Any Expr::OffsetOf::widen() const { return Any(*this); };

Expr::SizeOf::SizeOf(Type::Any forTpe) noexcept : Expr::Base(Type::IntU64()), forTpe(std::move(forTpe)) {}
uint32_t Expr::SizeOf::id() const { return variant_id; };
size_t Expr::SizeOf::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(forTpe)>()(forTpe) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Expr::SizeOf Expr::SizeOf::withForTpe(const Type::Any &v_) const { return Expr::SizeOf(v_); }
POLYREGION_EXPORT bool Expr::SizeOf::operator==(const Expr::SizeOf &rhs) const { return (this->forTpe == rhs.forTpe); }
POLYREGION_EXPORT bool Expr::SizeOf::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Expr::SizeOf &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Expr::SizeOf::operator Expr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<SizeOf>(*this)); }
Expr::Any Expr::SizeOf::widen() const { return Any(*this); };

Overload::Overload(std::vector<Type::Any> args, Type::Any rtn) noexcept : args(std::move(args)), rtn(std::move(rtn)) {}
size_t Overload::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(args)>()(args) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Overload Overload::withArgs(const std::vector<Type::Any> &v_) const { return Overload(v_, rtn); }
Overload Overload::withRtn(const Type::Any &v_) const { return Overload(args, v_); }
POLYREGION_EXPORT bool Overload::operator!=(const Overload &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool Overload::operator==(const Overload &rhs) const {
  return std::equal(args.begin(), args.end(), rhs.args.begin(), rhs.args.end(), [](auto &&l, auto &&r) { return l == r; })
         && (rtn == rhs.rtn);
}

AtomicOp::Base::Base() = default;
uint32_t AtomicOp::Any::id() const { return _v->id(); }
size_t AtomicOp::Any::hash_code() const { return _v->hash_code(); }
bool AtomicOp::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool AtomicOp::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool AtomicOp::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

AtomicOp::Xchg::Xchg() = default;
uint32_t AtomicOp::Xchg::id() const { return variant_id; };
size_t AtomicOp::Xchg::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool AtomicOp::Xchg::operator==(const AtomicOp::Xchg &rhs) const { return true; }
POLYREGION_EXPORT bool AtomicOp::Xchg::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool AtomicOp::Xchg::operator<(const AtomicOp::Xchg &rhs) const { return false; }
POLYREGION_EXPORT bool AtomicOp::Xchg::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
AtomicOp::Xchg::operator AtomicOp::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Xchg>(*this)); }
AtomicOp::Any AtomicOp::Xchg::widen() const { return Any(*this); };

AtomicOp::Add::Add() = default;
uint32_t AtomicOp::Add::id() const { return variant_id; };
size_t AtomicOp::Add::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool AtomicOp::Add::operator==(const AtomicOp::Add &rhs) const { return true; }
POLYREGION_EXPORT bool AtomicOp::Add::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool AtomicOp::Add::operator<(const AtomicOp::Add &rhs) const { return false; }
POLYREGION_EXPORT bool AtomicOp::Add::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
AtomicOp::Add::operator AtomicOp::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Add>(*this)); }
AtomicOp::Any AtomicOp::Add::widen() const { return Any(*this); };

AtomicOp::Sub::Sub() = default;
uint32_t AtomicOp::Sub::id() const { return variant_id; };
size_t AtomicOp::Sub::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool AtomicOp::Sub::operator==(const AtomicOp::Sub &rhs) const { return true; }
POLYREGION_EXPORT bool AtomicOp::Sub::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool AtomicOp::Sub::operator<(const AtomicOp::Sub &rhs) const { return false; }
POLYREGION_EXPORT bool AtomicOp::Sub::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
AtomicOp::Sub::operator AtomicOp::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Sub>(*this)); }
AtomicOp::Any AtomicOp::Sub::widen() const { return Any(*this); };

AtomicOp::And::And() = default;
uint32_t AtomicOp::And::id() const { return variant_id; };
size_t AtomicOp::And::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool AtomicOp::And::operator==(const AtomicOp::And &rhs) const { return true; }
POLYREGION_EXPORT bool AtomicOp::And::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool AtomicOp::And::operator<(const AtomicOp::And &rhs) const { return false; }
POLYREGION_EXPORT bool AtomicOp::And::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
AtomicOp::And::operator AtomicOp::Any() const { return std::static_pointer_cast<Base>(std::make_shared<And>(*this)); }
AtomicOp::Any AtomicOp::And::widen() const { return Any(*this); };

AtomicOp::Or::Or() = default;
uint32_t AtomicOp::Or::id() const { return variant_id; };
size_t AtomicOp::Or::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool AtomicOp::Or::operator==(const AtomicOp::Or &rhs) const { return true; }
POLYREGION_EXPORT bool AtomicOp::Or::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool AtomicOp::Or::operator<(const AtomicOp::Or &rhs) const { return false; }
POLYREGION_EXPORT bool AtomicOp::Or::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
AtomicOp::Or::operator AtomicOp::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Or>(*this)); }
AtomicOp::Any AtomicOp::Or::widen() const { return Any(*this); };

AtomicOp::Xor::Xor() = default;
uint32_t AtomicOp::Xor::id() const { return variant_id; };
size_t AtomicOp::Xor::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool AtomicOp::Xor::operator==(const AtomicOp::Xor &rhs) const { return true; }
POLYREGION_EXPORT bool AtomicOp::Xor::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool AtomicOp::Xor::operator<(const AtomicOp::Xor &rhs) const { return false; }
POLYREGION_EXPORT bool AtomicOp::Xor::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
AtomicOp::Xor::operator AtomicOp::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Xor>(*this)); }
AtomicOp::Any AtomicOp::Xor::widen() const { return Any(*this); };

AtomicOp::Min::Min() = default;
uint32_t AtomicOp::Min::id() const { return variant_id; };
size_t AtomicOp::Min::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool AtomicOp::Min::operator==(const AtomicOp::Min &rhs) const { return true; }
POLYREGION_EXPORT bool AtomicOp::Min::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool AtomicOp::Min::operator<(const AtomicOp::Min &rhs) const { return false; }
POLYREGION_EXPORT bool AtomicOp::Min::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
AtomicOp::Min::operator AtomicOp::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Min>(*this)); }
AtomicOp::Any AtomicOp::Min::widen() const { return Any(*this); };

AtomicOp::Max::Max() = default;
uint32_t AtomicOp::Max::id() const { return variant_id; };
size_t AtomicOp::Max::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool AtomicOp::Max::operator==(const AtomicOp::Max &rhs) const { return true; }
POLYREGION_EXPORT bool AtomicOp::Max::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool AtomicOp::Max::operator<(const AtomicOp::Max &rhs) const { return false; }
POLYREGION_EXPORT bool AtomicOp::Max::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
AtomicOp::Max::operator AtomicOp::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Max>(*this)); }
AtomicOp::Any AtomicOp::Max::widen() const { return Any(*this); };

MemScope::Base::Base() = default;
uint32_t MemScope::Any::id() const { return _v->id(); }
size_t MemScope::Any::hash_code() const { return _v->hash_code(); }
bool MemScope::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool MemScope::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool MemScope::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

MemScope::Subgroup::Subgroup() = default;
uint32_t MemScope::Subgroup::id() const { return variant_id; };
size_t MemScope::Subgroup::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool MemScope::Subgroup::operator==(const MemScope::Subgroup &rhs) const { return true; }
POLYREGION_EXPORT bool MemScope::Subgroup::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool MemScope::Subgroup::operator<(const MemScope::Subgroup &rhs) const { return false; }
POLYREGION_EXPORT bool MemScope::Subgroup::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
MemScope::Subgroup::operator MemScope::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Subgroup>(*this)); }
MemScope::Any MemScope::Subgroup::widen() const { return Any(*this); };

MemScope::Workgroup::Workgroup() = default;
uint32_t MemScope::Workgroup::id() const { return variant_id; };
size_t MemScope::Workgroup::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool MemScope::Workgroup::operator==(const MemScope::Workgroup &rhs) const { return true; }
POLYREGION_EXPORT bool MemScope::Workgroup::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool MemScope::Workgroup::operator<(const MemScope::Workgroup &rhs) const { return false; }
POLYREGION_EXPORT bool MemScope::Workgroup::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
MemScope::Workgroup::operator MemScope::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Workgroup>(*this)); }
MemScope::Any MemScope::Workgroup::widen() const { return Any(*this); };

MemScope::Device::Device() = default;
uint32_t MemScope::Device::id() const { return variant_id; };
size_t MemScope::Device::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool MemScope::Device::operator==(const MemScope::Device &rhs) const { return true; }
POLYREGION_EXPORT bool MemScope::Device::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool MemScope::Device::operator<(const MemScope::Device &rhs) const { return false; }
POLYREGION_EXPORT bool MemScope::Device::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
MemScope::Device::operator MemScope::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Device>(*this)); }
MemScope::Any MemScope::Device::widen() const { return Any(*this); };

MemScope::System::System() = default;
uint32_t MemScope::System::id() const { return variant_id; };
size_t MemScope::System::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool MemScope::System::operator==(const MemScope::System &rhs) const { return true; }
POLYREGION_EXPORT bool MemScope::System::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool MemScope::System::operator<(const MemScope::System &rhs) const { return false; }
POLYREGION_EXPORT bool MemScope::System::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
MemScope::System::operator MemScope::Any() const { return std::static_pointer_cast<Base>(std::make_shared<System>(*this)); }
MemScope::Any MemScope::System::widen() const { return Any(*this); };

MemOrder::Base::Base() = default;
uint32_t MemOrder::Any::id() const { return _v->id(); }
size_t MemOrder::Any::hash_code() const { return _v->hash_code(); }
bool MemOrder::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool MemOrder::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool MemOrder::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

MemOrder::Relaxed::Relaxed() = default;
uint32_t MemOrder::Relaxed::id() const { return variant_id; };
size_t MemOrder::Relaxed::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool MemOrder::Relaxed::operator==(const MemOrder::Relaxed &rhs) const { return true; }
POLYREGION_EXPORT bool MemOrder::Relaxed::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool MemOrder::Relaxed::operator<(const MemOrder::Relaxed &rhs) const { return false; }
POLYREGION_EXPORT bool MemOrder::Relaxed::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
MemOrder::Relaxed::operator MemOrder::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Relaxed>(*this)); }
MemOrder::Any MemOrder::Relaxed::widen() const { return Any(*this); };

MemOrder::Acquire::Acquire() = default;
uint32_t MemOrder::Acquire::id() const { return variant_id; };
size_t MemOrder::Acquire::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool MemOrder::Acquire::operator==(const MemOrder::Acquire &rhs) const { return true; }
POLYREGION_EXPORT bool MemOrder::Acquire::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool MemOrder::Acquire::operator<(const MemOrder::Acquire &rhs) const { return false; }
POLYREGION_EXPORT bool MemOrder::Acquire::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
MemOrder::Acquire::operator MemOrder::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Acquire>(*this)); }
MemOrder::Any MemOrder::Acquire::widen() const { return Any(*this); };

MemOrder::Release::Release() = default;
uint32_t MemOrder::Release::id() const { return variant_id; };
size_t MemOrder::Release::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool MemOrder::Release::operator==(const MemOrder::Release &rhs) const { return true; }
POLYREGION_EXPORT bool MemOrder::Release::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool MemOrder::Release::operator<(const MemOrder::Release &rhs) const { return false; }
POLYREGION_EXPORT bool MemOrder::Release::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
MemOrder::Release::operator MemOrder::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Release>(*this)); }
MemOrder::Any MemOrder::Release::widen() const { return Any(*this); };

MemOrder::AcqRel::AcqRel() = default;
uint32_t MemOrder::AcqRel::id() const { return variant_id; };
size_t MemOrder::AcqRel::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool MemOrder::AcqRel::operator==(const MemOrder::AcqRel &rhs) const { return true; }
POLYREGION_EXPORT bool MemOrder::AcqRel::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool MemOrder::AcqRel::operator<(const MemOrder::AcqRel &rhs) const { return false; }
POLYREGION_EXPORT bool MemOrder::AcqRel::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
MemOrder::AcqRel::operator MemOrder::Any() const { return std::static_pointer_cast<Base>(std::make_shared<AcqRel>(*this)); }
MemOrder::Any MemOrder::AcqRel::widen() const { return Any(*this); };

MemOrder::SeqCst::SeqCst() = default;
uint32_t MemOrder::SeqCst::id() const { return variant_id; };
size_t MemOrder::SeqCst::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool MemOrder::SeqCst::operator==(const MemOrder::SeqCst &rhs) const { return true; }
POLYREGION_EXPORT bool MemOrder::SeqCst::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool MemOrder::SeqCst::operator<(const MemOrder::SeqCst &rhs) const { return false; }
POLYREGION_EXPORT bool MemOrder::SeqCst::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
MemOrder::SeqCst::operator MemOrder::Any() const { return std::static_pointer_cast<Base>(std::make_shared<SeqCst>(*this)); }
MemOrder::Any MemOrder::SeqCst::widen() const { return Any(*this); };

Direction::Base::Base() = default;
uint32_t Direction::Any::id() const { return _v->id(); }
size_t Direction::Any::hash_code() const { return _v->hash_code(); }
bool Direction::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool Direction::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool Direction::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

Direction::LocalToRemote::LocalToRemote() = default;
uint32_t Direction::LocalToRemote::id() const { return variant_id; };
size_t Direction::LocalToRemote::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Direction::LocalToRemote::operator==(const Direction::LocalToRemote &rhs) const { return true; }
POLYREGION_EXPORT bool Direction::LocalToRemote::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool Direction::LocalToRemote::operator<(const Direction::LocalToRemote &rhs) const { return false; }
POLYREGION_EXPORT bool Direction::LocalToRemote::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Direction::LocalToRemote::operator Direction::Any() const { return std::static_pointer_cast<Base>(std::make_shared<LocalToRemote>(*this)); }
Direction::Any Direction::LocalToRemote::widen() const { return Any(*this); };

Direction::RemoteToLocal::RemoteToLocal() = default;
uint32_t Direction::RemoteToLocal::id() const { return variant_id; };
size_t Direction::RemoteToLocal::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Direction::RemoteToLocal::operator==(const Direction::RemoteToLocal &rhs) const { return true; }
POLYREGION_EXPORT bool Direction::RemoteToLocal::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool Direction::RemoteToLocal::operator<(const Direction::RemoteToLocal &rhs) const { return false; }
POLYREGION_EXPORT bool Direction::RemoteToLocal::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Direction::RemoteToLocal::operator Direction::Any() const { return std::static_pointer_cast<Base>(std::make_shared<RemoteToLocal>(*this)); }
Direction::Any Direction::RemoteToLocal::widen() const { return Any(*this); };

Direction::RemoteToRemote::RemoteToRemote() = default;
uint32_t Direction::RemoteToRemote::id() const { return variant_id; };
size_t Direction::RemoteToRemote::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Direction::RemoteToRemote::operator==(const Direction::RemoteToRemote &rhs) const { return true; }
POLYREGION_EXPORT bool Direction::RemoteToRemote::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool Direction::RemoteToRemote::operator<(const Direction::RemoteToRemote &rhs) const { return false; }
POLYREGION_EXPORT bool Direction::RemoteToRemote::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Direction::RemoteToRemote::operator Direction::Any() const {
  return std::static_pointer_cast<Base>(std::make_shared<RemoteToRemote>(*this));
}
Direction::Any Direction::RemoteToRemote::widen() const { return Any(*this); };

Spec::Base::Base(std::vector<Overload> overloads, std::vector<Term::Any> terms, Type::Any tpe) noexcept
    : overloads(std::move(overloads)), terms(std::move(terms)), tpe(std::move(tpe)) {}
uint32_t Spec::Any::id() const { return _v->id(); }
size_t Spec::Any::hash_code() const { return _v->hash_code(); }
std::vector<Overload> Spec::Any::overloads() const { return _v->overloads; }
std::vector<Term::Any> Spec::Any::terms() const { return _v->terms; }
Type::Any Spec::Any::tpe() const { return _v->tpe; }
bool Spec::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool Spec::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }

Spec::Assert::Assert(Term::Any code, Term::Any message) noexcept
    : Spec::Base({Overload({Type::IntU32(), Type::Ptr(Type::IntS8(), TypeSpace::Constant())}, Type::Unit0())}, {code, message},
                 Type::Unit0()),
      code(std::move(code)), message(std::move(message)) {}
uint32_t Spec::Assert::id() const { return variant_id; };
size_t Spec::Assert::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(code)>()(code) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(message)>()(message) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::Assert Spec::Assert::withCode(const Term::Any &v_) const { return Spec::Assert(v_, message); }
Spec::Assert Spec::Assert::withMessage(const Term::Any &v_) const { return Spec::Assert(code, v_); }
POLYREGION_EXPORT bool Spec::Assert::operator==(const Spec::Assert &rhs) const {
  return (this->code == rhs.code) && (this->message == rhs.message);
}
POLYREGION_EXPORT bool Spec::Assert::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::Assert &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::Assert::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Assert>(*this)); }
Spec::Any Spec::Assert::widen() const { return Any(*this); };

Spec::GpuBarrierGlobal::GpuBarrierGlobal() noexcept : Spec::Base({Overload({}, Type::Unit0())}, {}, Type::Unit0()) {}
uint32_t Spec::GpuBarrierGlobal::id() const { return variant_id; };
size_t Spec::GpuBarrierGlobal::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Spec::GpuBarrierGlobal::operator==(const Spec::GpuBarrierGlobal &rhs) const { return true; }
POLYREGION_EXPORT bool Spec::GpuBarrierGlobal::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Spec::GpuBarrierGlobal::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuBarrierGlobal>(*this)); }
Spec::Any Spec::GpuBarrierGlobal::widen() const { return Any(*this); };

Spec::GpuBarrierLocal::GpuBarrierLocal() noexcept : Spec::Base({Overload({}, Type::Unit0())}, {}, Type::Unit0()) {}
uint32_t Spec::GpuBarrierLocal::id() const { return variant_id; };
size_t Spec::GpuBarrierLocal::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Spec::GpuBarrierLocal::operator==(const Spec::GpuBarrierLocal &rhs) const { return true; }
POLYREGION_EXPORT bool Spec::GpuBarrierLocal::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Spec::GpuBarrierLocal::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuBarrierLocal>(*this)); }
Spec::Any Spec::GpuBarrierLocal::widen() const { return Any(*this); };

Spec::GpuBarrierAll::GpuBarrierAll() noexcept : Spec::Base({Overload({}, Type::Unit0())}, {}, Type::Unit0()) {}
uint32_t Spec::GpuBarrierAll::id() const { return variant_id; };
size_t Spec::GpuBarrierAll::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Spec::GpuBarrierAll::operator==(const Spec::GpuBarrierAll &rhs) const { return true; }
POLYREGION_EXPORT bool Spec::GpuBarrierAll::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Spec::GpuBarrierAll::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuBarrierAll>(*this)); }
Spec::Any Spec::GpuBarrierAll::widen() const { return Any(*this); };

Spec::GpuFenceGlobal::GpuFenceGlobal() noexcept : Spec::Base({Overload({}, Type::Unit0())}, {}, Type::Unit0()) {}
uint32_t Spec::GpuFenceGlobal::id() const { return variant_id; };
size_t Spec::GpuFenceGlobal::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Spec::GpuFenceGlobal::operator==(const Spec::GpuFenceGlobal &rhs) const { return true; }
POLYREGION_EXPORT bool Spec::GpuFenceGlobal::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Spec::GpuFenceGlobal::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuFenceGlobal>(*this)); }
Spec::Any Spec::GpuFenceGlobal::widen() const { return Any(*this); };

Spec::GpuFenceLocal::GpuFenceLocal() noexcept : Spec::Base({Overload({}, Type::Unit0())}, {}, Type::Unit0()) {}
uint32_t Spec::GpuFenceLocal::id() const { return variant_id; };
size_t Spec::GpuFenceLocal::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Spec::GpuFenceLocal::operator==(const Spec::GpuFenceLocal &rhs) const { return true; }
POLYREGION_EXPORT bool Spec::GpuFenceLocal::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Spec::GpuFenceLocal::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuFenceLocal>(*this)); }
Spec::Any Spec::GpuFenceLocal::widen() const { return Any(*this); };

Spec::GpuFenceAll::GpuFenceAll() noexcept : Spec::Base({Overload({}, Type::Unit0())}, {}, Type::Unit0()) {}
uint32_t Spec::GpuFenceAll::id() const { return variant_id; };
size_t Spec::GpuFenceAll::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Spec::GpuFenceAll::operator==(const Spec::GpuFenceAll &rhs) const { return true; }
POLYREGION_EXPORT bool Spec::GpuFenceAll::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Spec::GpuFenceAll::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuFenceAll>(*this)); }
Spec::Any Spec::GpuFenceAll::widen() const { return Any(*this); };

Spec::GpuGlobalIdx::GpuGlobalIdx(Term::Any dim) noexcept
    : Spec::Base({Overload({Type::IntU32()}, Type::IntU32())}, {dim}, Type::IntU32()), dim(std::move(dim)) {}
uint32_t Spec::GpuGlobalIdx::id() const { return variant_id; };
size_t Spec::GpuGlobalIdx::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(dim)>()(dim) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Spec::GpuGlobalIdx Spec::GpuGlobalIdx::withDim(const Term::Any &v_) const { return Spec::GpuGlobalIdx(v_); }
POLYREGION_EXPORT bool Spec::GpuGlobalIdx::operator==(const Spec::GpuGlobalIdx &rhs) const { return (this->dim == rhs.dim); }
POLYREGION_EXPORT bool Spec::GpuGlobalIdx::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuGlobalIdx &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuGlobalIdx::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuGlobalIdx>(*this)); }
Spec::Any Spec::GpuGlobalIdx::widen() const { return Any(*this); };

Spec::GpuGlobalSize::GpuGlobalSize(Term::Any dim) noexcept
    : Spec::Base({Overload({Type::IntU32()}, Type::IntU32())}, {dim}, Type::IntU32()), dim(std::move(dim)) {}
uint32_t Spec::GpuGlobalSize::id() const { return variant_id; };
size_t Spec::GpuGlobalSize::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(dim)>()(dim) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Spec::GpuGlobalSize Spec::GpuGlobalSize::withDim(const Term::Any &v_) const { return Spec::GpuGlobalSize(v_); }
POLYREGION_EXPORT bool Spec::GpuGlobalSize::operator==(const Spec::GpuGlobalSize &rhs) const { return (this->dim == rhs.dim); }
POLYREGION_EXPORT bool Spec::GpuGlobalSize::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuGlobalSize &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuGlobalSize::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuGlobalSize>(*this)); }
Spec::Any Spec::GpuGlobalSize::widen() const { return Any(*this); };

Spec::GpuGroupIdx::GpuGroupIdx(Term::Any dim) noexcept
    : Spec::Base({Overload({Type::IntU32()}, Type::IntU32())}, {dim}, Type::IntU32()), dim(std::move(dim)) {}
uint32_t Spec::GpuGroupIdx::id() const { return variant_id; };
size_t Spec::GpuGroupIdx::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(dim)>()(dim) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Spec::GpuGroupIdx Spec::GpuGroupIdx::withDim(const Term::Any &v_) const { return Spec::GpuGroupIdx(v_); }
POLYREGION_EXPORT bool Spec::GpuGroupIdx::operator==(const Spec::GpuGroupIdx &rhs) const { return (this->dim == rhs.dim); }
POLYREGION_EXPORT bool Spec::GpuGroupIdx::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuGroupIdx &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuGroupIdx::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuGroupIdx>(*this)); }
Spec::Any Spec::GpuGroupIdx::widen() const { return Any(*this); };

Spec::GpuGroupSize::GpuGroupSize(Term::Any dim) noexcept
    : Spec::Base({Overload({Type::IntU32()}, Type::IntU32())}, {dim}, Type::IntU32()), dim(std::move(dim)) {}
uint32_t Spec::GpuGroupSize::id() const { return variant_id; };
size_t Spec::GpuGroupSize::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(dim)>()(dim) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Spec::GpuGroupSize Spec::GpuGroupSize::withDim(const Term::Any &v_) const { return Spec::GpuGroupSize(v_); }
POLYREGION_EXPORT bool Spec::GpuGroupSize::operator==(const Spec::GpuGroupSize &rhs) const { return (this->dim == rhs.dim); }
POLYREGION_EXPORT bool Spec::GpuGroupSize::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuGroupSize &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuGroupSize::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuGroupSize>(*this)); }
Spec::Any Spec::GpuGroupSize::widen() const { return Any(*this); };

Spec::GpuLocalIdx::GpuLocalIdx(Term::Any dim) noexcept
    : Spec::Base({Overload({Type::IntU32()}, Type::IntU32())}, {dim}, Type::IntU32()), dim(std::move(dim)) {}
uint32_t Spec::GpuLocalIdx::id() const { return variant_id; };
size_t Spec::GpuLocalIdx::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(dim)>()(dim) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Spec::GpuLocalIdx Spec::GpuLocalIdx::withDim(const Term::Any &v_) const { return Spec::GpuLocalIdx(v_); }
POLYREGION_EXPORT bool Spec::GpuLocalIdx::operator==(const Spec::GpuLocalIdx &rhs) const { return (this->dim == rhs.dim); }
POLYREGION_EXPORT bool Spec::GpuLocalIdx::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuLocalIdx &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuLocalIdx::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuLocalIdx>(*this)); }
Spec::Any Spec::GpuLocalIdx::widen() const { return Any(*this); };

Spec::GpuLocalSize::GpuLocalSize(Term::Any dim) noexcept
    : Spec::Base({Overload({Type::IntU32()}, Type::IntU32())}, {dim}, Type::IntU32()), dim(std::move(dim)) {}
uint32_t Spec::GpuLocalSize::id() const { return variant_id; };
size_t Spec::GpuLocalSize::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(dim)>()(dim) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Spec::GpuLocalSize Spec::GpuLocalSize::withDim(const Term::Any &v_) const { return Spec::GpuLocalSize(v_); }
POLYREGION_EXPORT bool Spec::GpuLocalSize::operator==(const Spec::GpuLocalSize &rhs) const { return (this->dim == rhs.dim); }
POLYREGION_EXPORT bool Spec::GpuLocalSize::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuLocalSize &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuLocalSize::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuLocalSize>(*this)); }
Spec::Any Spec::GpuLocalSize::widen() const { return Any(*this); };

Spec::GpuLaneIdx::GpuLaneIdx() noexcept : Spec::Base({Overload({}, Type::IntU32())}, {}, Type::IntU32()) {}
uint32_t Spec::GpuLaneIdx::id() const { return variant_id; };
size_t Spec::GpuLaneIdx::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Spec::GpuLaneIdx::operator==(const Spec::GpuLaneIdx &rhs) const { return true; }
POLYREGION_EXPORT bool Spec::GpuLaneIdx::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Spec::GpuLaneIdx::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuLaneIdx>(*this)); }
Spec::Any Spec::GpuLaneIdx::widen() const { return Any(*this); };

Spec::GpuSubgroupSize::GpuSubgroupSize() noexcept : Spec::Base({Overload({}, Type::IntU32())}, {}, Type::IntU32()) {}
uint32_t Spec::GpuSubgroupSize::id() const { return variant_id; };
size_t Spec::GpuSubgroupSize::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Spec::GpuSubgroupSize::operator==(const Spec::GpuSubgroupSize &rhs) const { return true; }
POLYREGION_EXPORT bool Spec::GpuSubgroupSize::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
Spec::GpuSubgroupSize::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuSubgroupSize>(*this)); }
Spec::Any Spec::GpuSubgroupSize::widen() const { return Any(*this); };

Spec::GpuShuffleDown::GpuShuffleDown(Term::Any value, Term::Any delta, Term::Any width, Term::Any mask, Type::Any rtn) noexcept
    : Spec::Base({}, {value, delta, width, mask}, rtn), value(std::move(value)), delta(std::move(delta)), width(std::move(width)),
      mask(std::move(mask)), rtn(std::move(rtn)) {}
uint32_t Spec::GpuShuffleDown::id() const { return variant_id; };
size_t Spec::GpuShuffleDown::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(delta)>()(delta) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(width)>()(width) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(mask)>()(mask) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuShuffleDown Spec::GpuShuffleDown::withValue(const Term::Any &v_) const {
  return Spec::GpuShuffleDown(v_, delta, width, mask, rtn);
}
Spec::GpuShuffleDown Spec::GpuShuffleDown::withDelta(const Term::Any &v_) const {
  return Spec::GpuShuffleDown(value, v_, width, mask, rtn);
}
Spec::GpuShuffleDown Spec::GpuShuffleDown::withWidth(const Term::Any &v_) const {
  return Spec::GpuShuffleDown(value, delta, v_, mask, rtn);
}
Spec::GpuShuffleDown Spec::GpuShuffleDown::withMask(const Term::Any &v_) const {
  return Spec::GpuShuffleDown(value, delta, width, v_, rtn);
}
Spec::GpuShuffleDown Spec::GpuShuffleDown::withRtn(const Type::Any &v_) const {
  return Spec::GpuShuffleDown(value, delta, width, mask, v_);
}
POLYREGION_EXPORT bool Spec::GpuShuffleDown::operator==(const Spec::GpuShuffleDown &rhs) const {
  return (this->value == rhs.value) && (this->delta == rhs.delta) && (this->width == rhs.width) && (this->mask == rhs.mask)
         && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Spec::GpuShuffleDown::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuShuffleDown &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuShuffleDown::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuShuffleDown>(*this)); }
Spec::Any Spec::GpuShuffleDown::widen() const { return Any(*this); };

Spec::GpuShuffleUp::GpuShuffleUp(Term::Any value, Term::Any delta, Term::Any width, Term::Any mask, Type::Any rtn) noexcept
    : Spec::Base({}, {value, delta, width, mask}, rtn), value(std::move(value)), delta(std::move(delta)), width(std::move(width)),
      mask(std::move(mask)), rtn(std::move(rtn)) {}
uint32_t Spec::GpuShuffleUp::id() const { return variant_id; };
size_t Spec::GpuShuffleUp::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(delta)>()(delta) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(width)>()(width) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(mask)>()(mask) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuShuffleUp Spec::GpuShuffleUp::withValue(const Term::Any &v_) const { return Spec::GpuShuffleUp(v_, delta, width, mask, rtn); }
Spec::GpuShuffleUp Spec::GpuShuffleUp::withDelta(const Term::Any &v_) const { return Spec::GpuShuffleUp(value, v_, width, mask, rtn); }
Spec::GpuShuffleUp Spec::GpuShuffleUp::withWidth(const Term::Any &v_) const { return Spec::GpuShuffleUp(value, delta, v_, mask, rtn); }
Spec::GpuShuffleUp Spec::GpuShuffleUp::withMask(const Term::Any &v_) const { return Spec::GpuShuffleUp(value, delta, width, v_, rtn); }
Spec::GpuShuffleUp Spec::GpuShuffleUp::withRtn(const Type::Any &v_) const { return Spec::GpuShuffleUp(value, delta, width, mask, v_); }
POLYREGION_EXPORT bool Spec::GpuShuffleUp::operator==(const Spec::GpuShuffleUp &rhs) const {
  return (this->value == rhs.value) && (this->delta == rhs.delta) && (this->width == rhs.width) && (this->mask == rhs.mask)
         && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Spec::GpuShuffleUp::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuShuffleUp &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuShuffleUp::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuShuffleUp>(*this)); }
Spec::Any Spec::GpuShuffleUp::widen() const { return Any(*this); };

Spec::GpuShuffleIdx::GpuShuffleIdx(Term::Any value, Term::Any srcLane, Term::Any width, Term::Any mask, Type::Any rtn) noexcept
    : Spec::Base({}, {value, srcLane, width, mask}, rtn), value(std::move(value)), srcLane(std::move(srcLane)), width(std::move(width)),
      mask(std::move(mask)), rtn(std::move(rtn)) {}
uint32_t Spec::GpuShuffleIdx::id() const { return variant_id; };
size_t Spec::GpuShuffleIdx::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(srcLane)>()(srcLane) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(width)>()(width) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(mask)>()(mask) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuShuffleIdx Spec::GpuShuffleIdx::withValue(const Term::Any &v_) const { return Spec::GpuShuffleIdx(v_, srcLane, width, mask, rtn); }
Spec::GpuShuffleIdx Spec::GpuShuffleIdx::withSrcLane(const Term::Any &v_) const { return Spec::GpuShuffleIdx(value, v_, width, mask, rtn); }
Spec::GpuShuffleIdx Spec::GpuShuffleIdx::withWidth(const Term::Any &v_) const { return Spec::GpuShuffleIdx(value, srcLane, v_, mask, rtn); }
Spec::GpuShuffleIdx Spec::GpuShuffleIdx::withMask(const Term::Any &v_) const { return Spec::GpuShuffleIdx(value, srcLane, width, v_, rtn); }
Spec::GpuShuffleIdx Spec::GpuShuffleIdx::withRtn(const Type::Any &v_) const { return Spec::GpuShuffleIdx(value, srcLane, width, mask, v_); }
POLYREGION_EXPORT bool Spec::GpuShuffleIdx::operator==(const Spec::GpuShuffleIdx &rhs) const {
  return (this->value == rhs.value) && (this->srcLane == rhs.srcLane) && (this->width == rhs.width) && (this->mask == rhs.mask)
         && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Spec::GpuShuffleIdx::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuShuffleIdx &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuShuffleIdx::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuShuffleIdx>(*this)); }
Spec::Any Spec::GpuShuffleIdx::widen() const { return Any(*this); };

Spec::GpuShuffleXor::GpuShuffleXor(Term::Any value, Term::Any laneMask, Term::Any width, Term::Any mask, Type::Any rtn) noexcept
    : Spec::Base({}, {value, laneMask, width, mask}, rtn), value(std::move(value)), laneMask(std::move(laneMask)), width(std::move(width)),
      mask(std::move(mask)), rtn(std::move(rtn)) {}
uint32_t Spec::GpuShuffleXor::id() const { return variant_id; };
size_t Spec::GpuShuffleXor::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(laneMask)>()(laneMask) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(width)>()(width) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(mask)>()(mask) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuShuffleXor Spec::GpuShuffleXor::withValue(const Term::Any &v_) const {
  return Spec::GpuShuffleXor(v_, laneMask, width, mask, rtn);
}
Spec::GpuShuffleXor Spec::GpuShuffleXor::withLaneMask(const Term::Any &v_) const {
  return Spec::GpuShuffleXor(value, v_, width, mask, rtn);
}
Spec::GpuShuffleXor Spec::GpuShuffleXor::withWidth(const Term::Any &v_) const {
  return Spec::GpuShuffleXor(value, laneMask, v_, mask, rtn);
}
Spec::GpuShuffleXor Spec::GpuShuffleXor::withMask(const Term::Any &v_) const {
  return Spec::GpuShuffleXor(value, laneMask, width, v_, rtn);
}
Spec::GpuShuffleXor Spec::GpuShuffleXor::withRtn(const Type::Any &v_) const {
  return Spec::GpuShuffleXor(value, laneMask, width, mask, v_);
}
POLYREGION_EXPORT bool Spec::GpuShuffleXor::operator==(const Spec::GpuShuffleXor &rhs) const {
  return (this->value == rhs.value) && (this->laneMask == rhs.laneMask) && (this->width == rhs.width) && (this->mask == rhs.mask)
         && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Spec::GpuShuffleXor::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuShuffleXor &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuShuffleXor::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuShuffleXor>(*this)); }
Spec::Any Spec::GpuShuffleXor::widen() const { return Any(*this); };

Spec::GpuSubgroupBarrier::GpuSubgroupBarrier(Term::Any mask) noexcept
    : Spec::Base({Overload({Type::IntU32()}, Type::Unit0())}, {mask}, Type::Unit0()), mask(std::move(mask)) {}
uint32_t Spec::GpuSubgroupBarrier::id() const { return variant_id; };
size_t Spec::GpuSubgroupBarrier::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(mask)>()(mask) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Spec::GpuSubgroupBarrier Spec::GpuSubgroupBarrier::withMask(const Term::Any &v_) const { return Spec::GpuSubgroupBarrier(v_); }
POLYREGION_EXPORT bool Spec::GpuSubgroupBarrier::operator==(const Spec::GpuSubgroupBarrier &rhs) const { return (this->mask == rhs.mask); }
POLYREGION_EXPORT bool Spec::GpuSubgroupBarrier::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuSubgroupBarrier &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuSubgroupBarrier::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuSubgroupBarrier>(*this)); }
Spec::Any Spec::GpuSubgroupBarrier::widen() const { return Any(*this); };

Spec::GpuBallot::GpuBallot(Term::Any mask, Term::Any pred) noexcept
    : Spec::Base({Overload({Type::IntU32(), Type::Bool1()}, Type::IntU32())}, {mask, pred}, Type::IntU32()), mask(std::move(mask)),
      pred(std::move(pred)) {}
uint32_t Spec::GpuBallot::id() const { return variant_id; };
size_t Spec::GpuBallot::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(mask)>()(mask) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(pred)>()(pred) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuBallot Spec::GpuBallot::withMask(const Term::Any &v_) const { return Spec::GpuBallot(v_, pred); }
Spec::GpuBallot Spec::GpuBallot::withPred(const Term::Any &v_) const { return Spec::GpuBallot(mask, v_); }
POLYREGION_EXPORT bool Spec::GpuBallot::operator==(const Spec::GpuBallot &rhs) const {
  return (this->mask == rhs.mask) && (this->pred == rhs.pred);
}
POLYREGION_EXPORT bool Spec::GpuBallot::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuBallot &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuBallot::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuBallot>(*this)); }
Spec::Any Spec::GpuBallot::widen() const { return Any(*this); };

Spec::GpuVoteAny::GpuVoteAny(Term::Any mask, Term::Any pred) noexcept
    : Spec::Base({Overload({Type::IntU32(), Type::Bool1()}, Type::Bool1())}, {mask, pred}, Type::Bool1()), mask(std::move(mask)),
      pred(std::move(pred)) {}
uint32_t Spec::GpuVoteAny::id() const { return variant_id; };
size_t Spec::GpuVoteAny::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(mask)>()(mask) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(pred)>()(pred) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuVoteAny Spec::GpuVoteAny::withMask(const Term::Any &v_) const { return Spec::GpuVoteAny(v_, pred); }
Spec::GpuVoteAny Spec::GpuVoteAny::withPred(const Term::Any &v_) const { return Spec::GpuVoteAny(mask, v_); }
POLYREGION_EXPORT bool Spec::GpuVoteAny::operator==(const Spec::GpuVoteAny &rhs) const {
  return (this->mask == rhs.mask) && (this->pred == rhs.pred);
}
POLYREGION_EXPORT bool Spec::GpuVoteAny::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuVoteAny &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuVoteAny::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuVoteAny>(*this)); }
Spec::Any Spec::GpuVoteAny::widen() const { return Any(*this); };

Spec::GpuVoteAll::GpuVoteAll(Term::Any mask, Term::Any pred) noexcept
    : Spec::Base({Overload({Type::IntU32(), Type::Bool1()}, Type::Bool1())}, {mask, pred}, Type::Bool1()), mask(std::move(mask)),
      pred(std::move(pred)) {}
uint32_t Spec::GpuVoteAll::id() const { return variant_id; };
size_t Spec::GpuVoteAll::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(mask)>()(mask) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(pred)>()(pred) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuVoteAll Spec::GpuVoteAll::withMask(const Term::Any &v_) const { return Spec::GpuVoteAll(v_, pred); }
Spec::GpuVoteAll Spec::GpuVoteAll::withPred(const Term::Any &v_) const { return Spec::GpuVoteAll(mask, v_); }
POLYREGION_EXPORT bool Spec::GpuVoteAll::operator==(const Spec::GpuVoteAll &rhs) const {
  return (this->mask == rhs.mask) && (this->pred == rhs.pred);
}
POLYREGION_EXPORT bool Spec::GpuVoteAll::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuVoteAll &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuVoteAll::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuVoteAll>(*this)); }
Spec::Any Spec::GpuVoteAll::widen() const { return Any(*this); };

Spec::GpuAtomicRMW::GpuAtomicRMW(AtomicOp::Any op, Term::Any ptr, Term::Any value, MemScope::Any scope, MemOrder::Any order,
                                 Type::Any rtn) noexcept
    : Spec::Base({}, {ptr, value}, rtn), op(std::move(op)), ptr(std::move(ptr)), value(std::move(value)), scope(std::move(scope)),
      order(std::move(order)), rtn(std::move(rtn)) {}
uint32_t Spec::GpuAtomicRMW::id() const { return variant_id; };
size_t Spec::GpuAtomicRMW::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(op)>()(op) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(ptr)>()(ptr) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(scope)>()(scope) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(order)>()(order) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuAtomicRMW Spec::GpuAtomicRMW::withOp(const AtomicOp::Any &v_) const {
  return Spec::GpuAtomicRMW(v_, ptr, value, scope, order, rtn);
}
Spec::GpuAtomicRMW Spec::GpuAtomicRMW::withPtr(const Term::Any &v_) const { return Spec::GpuAtomicRMW(op, v_, value, scope, order, rtn); }
Spec::GpuAtomicRMW Spec::GpuAtomicRMW::withValue(const Term::Any &v_) const { return Spec::GpuAtomicRMW(op, ptr, v_, scope, order, rtn); }
Spec::GpuAtomicRMW Spec::GpuAtomicRMW::withScope(const MemScope::Any &v_) const {
  return Spec::GpuAtomicRMW(op, ptr, value, v_, order, rtn);
}
Spec::GpuAtomicRMW Spec::GpuAtomicRMW::withOrder(const MemOrder::Any &v_) const {
  return Spec::GpuAtomicRMW(op, ptr, value, scope, v_, rtn);
}
Spec::GpuAtomicRMW Spec::GpuAtomicRMW::withRtn(const Type::Any &v_) const { return Spec::GpuAtomicRMW(op, ptr, value, scope, order, v_); }
POLYREGION_EXPORT bool Spec::GpuAtomicRMW::operator==(const Spec::GpuAtomicRMW &rhs) const {
  return (this->op == rhs.op) && (this->ptr == rhs.ptr) && (this->value == rhs.value) && (this->scope == rhs.scope)
         && (this->order == rhs.order) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Spec::GpuAtomicRMW::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuAtomicRMW &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuAtomicRMW::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuAtomicRMW>(*this)); }
Spec::Any Spec::GpuAtomicRMW::widen() const { return Any(*this); };

Spec::GpuAtomicCAS::GpuAtomicCAS(Term::Any ptr, Term::Any expected, Term::Any desired, MemScope::Any scope, MemOrder::Any order,
                                 Type::Any rtn) noexcept
    : Spec::Base({}, {ptr, expected, desired}, rtn), ptr(std::move(ptr)), expected(std::move(expected)), desired(std::move(desired)),
      scope(std::move(scope)), order(std::move(order)), rtn(std::move(rtn)) {}
uint32_t Spec::GpuAtomicCAS::id() const { return variant_id; };
size_t Spec::GpuAtomicCAS::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(ptr)>()(ptr) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(expected)>()(expected) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(desired)>()(desired) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(scope)>()(scope) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(order)>()(order) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuAtomicCAS Spec::GpuAtomicCAS::withPtr(const Term::Any &v_) const {
  return Spec::GpuAtomicCAS(v_, expected, desired, scope, order, rtn);
}
Spec::GpuAtomicCAS Spec::GpuAtomicCAS::withExpected(const Term::Any &v_) const {
  return Spec::GpuAtomicCAS(ptr, v_, desired, scope, order, rtn);
}
Spec::GpuAtomicCAS Spec::GpuAtomicCAS::withDesired(const Term::Any &v_) const {
  return Spec::GpuAtomicCAS(ptr, expected, v_, scope, order, rtn);
}
Spec::GpuAtomicCAS Spec::GpuAtomicCAS::withScope(const MemScope::Any &v_) const {
  return Spec::GpuAtomicCAS(ptr, expected, desired, v_, order, rtn);
}
Spec::GpuAtomicCAS Spec::GpuAtomicCAS::withOrder(const MemOrder::Any &v_) const {
  return Spec::GpuAtomicCAS(ptr, expected, desired, scope, v_, rtn);
}
Spec::GpuAtomicCAS Spec::GpuAtomicCAS::withRtn(const Type::Any &v_) const {
  return Spec::GpuAtomicCAS(ptr, expected, desired, scope, order, v_);
}
POLYREGION_EXPORT bool Spec::GpuAtomicCAS::operator==(const Spec::GpuAtomicCAS &rhs) const {
  return (this->ptr == rhs.ptr) && (this->expected == rhs.expected) && (this->desired == rhs.desired) && (this->scope == rhs.scope)
         && (this->order == rhs.order) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Spec::GpuAtomicCAS::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuAtomicCAS &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuAtomicCAS::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuAtomicCAS>(*this)); }
Spec::Any Spec::GpuAtomicCAS::widen() const { return Any(*this); };

Spec::GpuGroupReduce::GpuGroupReduce(AtomicOp::Any op, Term::Any value, Type::Any rtn) noexcept
    : Spec::Base({}, {value}, rtn), op(std::move(op)), value(std::move(value)), rtn(std::move(rtn)) {}
uint32_t Spec::GpuGroupReduce::id() const { return variant_id; };
size_t Spec::GpuGroupReduce::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(op)>()(op) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuGroupReduce Spec::GpuGroupReduce::withOp(const AtomicOp::Any &v_) const { return Spec::GpuGroupReduce(v_, value, rtn); }
Spec::GpuGroupReduce Spec::GpuGroupReduce::withValue(const Term::Any &v_) const { return Spec::GpuGroupReduce(op, v_, rtn); }
Spec::GpuGroupReduce Spec::GpuGroupReduce::withRtn(const Type::Any &v_) const { return Spec::GpuGroupReduce(op, value, v_); }
POLYREGION_EXPORT bool Spec::GpuGroupReduce::operator==(const Spec::GpuGroupReduce &rhs) const {
  return (this->op == rhs.op) && (this->value == rhs.value) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Spec::GpuGroupReduce::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuGroupReduce &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuGroupReduce::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuGroupReduce>(*this)); }
Spec::Any Spec::GpuGroupReduce::widen() const { return Any(*this); };

Spec::GpuGroupInclusiveScan::GpuGroupInclusiveScan(AtomicOp::Any op, Term::Any value, Type::Any rtn) noexcept
    : Spec::Base({}, {value}, rtn), op(std::move(op)), value(std::move(value)), rtn(std::move(rtn)) {}
uint32_t Spec::GpuGroupInclusiveScan::id() const { return variant_id; };
size_t Spec::GpuGroupInclusiveScan::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(op)>()(op) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuGroupInclusiveScan Spec::GpuGroupInclusiveScan::withOp(const AtomicOp::Any &v_) const {
  return Spec::GpuGroupInclusiveScan(v_, value, rtn);
}
Spec::GpuGroupInclusiveScan Spec::GpuGroupInclusiveScan::withValue(const Term::Any &v_) const {
  return Spec::GpuGroupInclusiveScan(op, v_, rtn);
}
Spec::GpuGroupInclusiveScan Spec::GpuGroupInclusiveScan::withRtn(const Type::Any &v_) const {
  return Spec::GpuGroupInclusiveScan(op, value, v_);
}
POLYREGION_EXPORT bool Spec::GpuGroupInclusiveScan::operator==(const Spec::GpuGroupInclusiveScan &rhs) const {
  return (this->op == rhs.op) && (this->value == rhs.value) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Spec::GpuGroupInclusiveScan::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuGroupInclusiveScan &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuGroupInclusiveScan::operator Spec::Any() const {
  return std::static_pointer_cast<Base>(std::make_shared<GpuGroupInclusiveScan>(*this));
}
Spec::Any Spec::GpuGroupInclusiveScan::widen() const { return Any(*this); };

Spec::GpuGroupExclusiveScan::GpuGroupExclusiveScan(AtomicOp::Any op, Term::Any value, Type::Any rtn) noexcept
    : Spec::Base({}, {value}, rtn), op(std::move(op)), value(std::move(value)), rtn(std::move(rtn)) {}
uint32_t Spec::GpuGroupExclusiveScan::id() const { return variant_id; };
size_t Spec::GpuGroupExclusiveScan::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(op)>()(op) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuGroupExclusiveScan Spec::GpuGroupExclusiveScan::withOp(const AtomicOp::Any &v_) const {
  return Spec::GpuGroupExclusiveScan(v_, value, rtn);
}
Spec::GpuGroupExclusiveScan Spec::GpuGroupExclusiveScan::withValue(const Term::Any &v_) const {
  return Spec::GpuGroupExclusiveScan(op, v_, rtn);
}
Spec::GpuGroupExclusiveScan Spec::GpuGroupExclusiveScan::withRtn(const Type::Any &v_) const {
  return Spec::GpuGroupExclusiveScan(op, value, v_);
}
POLYREGION_EXPORT bool Spec::GpuGroupExclusiveScan::operator==(const Spec::GpuGroupExclusiveScan &rhs) const {
  return (this->op == rhs.op) && (this->value == rhs.value) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Spec::GpuGroupExclusiveScan::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuGroupExclusiveScan &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuGroupExclusiveScan::operator Spec::Any() const {
  return std::static_pointer_cast<Base>(std::make_shared<GpuGroupExclusiveScan>(*this));
}
Spec::Any Spec::GpuGroupExclusiveScan::widen() const { return Any(*this); };

Spec::GpuVolatileLoad::GpuVolatileLoad(Term::Any ptr, Type::Any rtn) noexcept
    : Spec::Base({}, {ptr}, rtn), ptr(std::move(ptr)), rtn(std::move(rtn)) {}
uint32_t Spec::GpuVolatileLoad::id() const { return variant_id; };
size_t Spec::GpuVolatileLoad::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(ptr)>()(ptr) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuVolatileLoad Spec::GpuVolatileLoad::withPtr(const Term::Any &v_) const { return Spec::GpuVolatileLoad(v_, rtn); }
Spec::GpuVolatileLoad Spec::GpuVolatileLoad::withRtn(const Type::Any &v_) const { return Spec::GpuVolatileLoad(ptr, v_); }
POLYREGION_EXPORT bool Spec::GpuVolatileLoad::operator==(const Spec::GpuVolatileLoad &rhs) const {
  return (this->ptr == rhs.ptr) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Spec::GpuVolatileLoad::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuVolatileLoad &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuVolatileLoad::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuVolatileLoad>(*this)); }
Spec::Any Spec::GpuVolatileLoad::widen() const { return Any(*this); };

Spec::GpuVolatileStore::GpuVolatileStore(Term::Any ptr, Term::Any value) noexcept
    : Spec::Base({}, {ptr, value}, Type::Unit0()), ptr(std::move(ptr)), value(std::move(value)) {}
uint32_t Spec::GpuVolatileStore::id() const { return variant_id; };
size_t Spec::GpuVolatileStore::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(ptr)>()(ptr) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::GpuVolatileStore Spec::GpuVolatileStore::withPtr(const Term::Any &v_) const { return Spec::GpuVolatileStore(v_, value); }
Spec::GpuVolatileStore Spec::GpuVolatileStore::withValue(const Term::Any &v_) const { return Spec::GpuVolatileStore(ptr, v_); }
POLYREGION_EXPORT bool Spec::GpuVolatileStore::operator==(const Spec::GpuVolatileStore &rhs) const {
  return (this->ptr == rhs.ptr) && (this->value == rhs.value);
}
POLYREGION_EXPORT bool Spec::GpuVolatileStore::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::GpuVolatileStore &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::GpuVolatileStore::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<GpuVolatileStore>(*this)); }
Spec::Any Spec::GpuVolatileStore::widen() const { return Any(*this); };

Spec::RemoteLaunch::RemoteLaunch(Term::Any context, Term::Any kernel, std::vector<Type::Any> tpeArgs, Term::Any gridX, Term::Any gridY,
                                 Term::Any gridZ, Term::Any blockX, Term::Any blockY, Term::Any blockZ, Term::Any shmem,
                                 std::vector<Term::Any> args) noexcept
    : Spec::Base({}, ([&] {
                   auto _xs = args;
                   _xs.insert(_xs.begin(), {context, kernel, gridX, gridY, gridZ, blockX, blockY, blockZ, shmem});
                   return _xs;
                 }()),
                 Type::Unit0()),
      context(std::move(context)), kernel(std::move(kernel)), tpeArgs(std::move(tpeArgs)), gridX(std::move(gridX)), gridY(std::move(gridY)),
      gridZ(std::move(gridZ)), blockX(std::move(blockX)), blockY(std::move(blockY)), blockZ(std::move(blockZ)), shmem(std::move(shmem)),
      args(std::move(args)) {}
uint32_t Spec::RemoteLaunch::id() const { return variant_id; };
size_t Spec::RemoteLaunch::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(context)>()(context) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(kernel)>()(kernel) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(tpeArgs)>()(tpeArgs) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(gridX)>()(gridX) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(gridY)>()(gridY) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(gridZ)>()(gridZ) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(blockX)>()(blockX) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(blockY)>()(blockY) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(blockZ)>()(blockZ) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(shmem)>()(shmem) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(args)>()(args) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::RemoteLaunch Spec::RemoteLaunch::withContext(const Term::Any &v_) const {
  return Spec::RemoteLaunch(v_, kernel, tpeArgs, gridX, gridY, gridZ, blockX, blockY, blockZ, shmem, args);
}
Spec::RemoteLaunch Spec::RemoteLaunch::withKernel(const Term::Any &v_) const {
  return Spec::RemoteLaunch(context, v_, tpeArgs, gridX, gridY, gridZ, blockX, blockY, blockZ, shmem, args);
}
Spec::RemoteLaunch Spec::RemoteLaunch::withTpeArgs(const std::vector<Type::Any> &v_) const {
  return Spec::RemoteLaunch(context, kernel, v_, gridX, gridY, gridZ, blockX, blockY, blockZ, shmem, args);
}
Spec::RemoteLaunch Spec::RemoteLaunch::withGridX(const Term::Any &v_) const {
  return Spec::RemoteLaunch(context, kernel, tpeArgs, v_, gridY, gridZ, blockX, blockY, blockZ, shmem, args);
}
Spec::RemoteLaunch Spec::RemoteLaunch::withGridY(const Term::Any &v_) const {
  return Spec::RemoteLaunch(context, kernel, tpeArgs, gridX, v_, gridZ, blockX, blockY, blockZ, shmem, args);
}
Spec::RemoteLaunch Spec::RemoteLaunch::withGridZ(const Term::Any &v_) const {
  return Spec::RemoteLaunch(context, kernel, tpeArgs, gridX, gridY, v_, blockX, blockY, blockZ, shmem, args);
}
Spec::RemoteLaunch Spec::RemoteLaunch::withBlockX(const Term::Any &v_) const {
  return Spec::RemoteLaunch(context, kernel, tpeArgs, gridX, gridY, gridZ, v_, blockY, blockZ, shmem, args);
}
Spec::RemoteLaunch Spec::RemoteLaunch::withBlockY(const Term::Any &v_) const {
  return Spec::RemoteLaunch(context, kernel, tpeArgs, gridX, gridY, gridZ, blockX, v_, blockZ, shmem, args);
}
Spec::RemoteLaunch Spec::RemoteLaunch::withBlockZ(const Term::Any &v_) const {
  return Spec::RemoteLaunch(context, kernel, tpeArgs, gridX, gridY, gridZ, blockX, blockY, v_, shmem, args);
}
Spec::RemoteLaunch Spec::RemoteLaunch::withShmem(const Term::Any &v_) const {
  return Spec::RemoteLaunch(context, kernel, tpeArgs, gridX, gridY, gridZ, blockX, blockY, blockZ, v_, args);
}
Spec::RemoteLaunch Spec::RemoteLaunch::withArgs(const std::vector<Term::Any> &v_) const {
  return Spec::RemoteLaunch(context, kernel, tpeArgs, gridX, gridY, gridZ, blockX, blockY, blockZ, shmem, v_);
}
POLYREGION_EXPORT bool Spec::RemoteLaunch::operator==(const Spec::RemoteLaunch &rhs) const {
  return (this->context == rhs.context) && (this->kernel == rhs.kernel)
         && std::equal(this->tpeArgs.begin(), this->tpeArgs.end(), rhs.tpeArgs.begin(), rhs.tpeArgs.end(),
                       [](auto &&l, auto &&r) { return l == r; })
         && (this->gridX == rhs.gridX) && (this->gridY == rhs.gridY) && (this->gridZ == rhs.gridZ) && (this->blockX == rhs.blockX)
         && (this->blockY == rhs.blockY) && (this->blockZ == rhs.blockZ) && (this->shmem == rhs.shmem)
         && std::equal(this->args.begin(), this->args.end(), rhs.args.begin(), rhs.args.end(), [](auto &&l, auto &&r) { return l == r; });
}
POLYREGION_EXPORT bool Spec::RemoteLaunch::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::RemoteLaunch &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::RemoteLaunch::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<RemoteLaunch>(*this)); }
Spec::Any Spec::RemoteLaunch::widen() const { return Any(*this); };

Spec::RemoteAlloc::RemoteAlloc(Term::Any context, Term::Any bytes) noexcept
    : Spec::Base({}, {context, bytes}, Type::Ptr(Type::IntU8(), TypeSpace::Global())), context(std::move(context)),
      bytes(std::move(bytes)) {}
uint32_t Spec::RemoteAlloc::id() const { return variant_id; };
size_t Spec::RemoteAlloc::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(context)>()(context) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(bytes)>()(bytes) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::RemoteAlloc Spec::RemoteAlloc::withContext(const Term::Any &v_) const { return Spec::RemoteAlloc(v_, bytes); }
Spec::RemoteAlloc Spec::RemoteAlloc::withBytes(const Term::Any &v_) const { return Spec::RemoteAlloc(context, v_); }
POLYREGION_EXPORT bool Spec::RemoteAlloc::operator==(const Spec::RemoteAlloc &rhs) const {
  return (this->context == rhs.context) && (this->bytes == rhs.bytes);
}
POLYREGION_EXPORT bool Spec::RemoteAlloc::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::RemoteAlloc &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::RemoteAlloc::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<RemoteAlloc>(*this)); }
Spec::Any Spec::RemoteAlloc::widen() const { return Any(*this); };

Spec::RemoteTempAlloc::RemoteTempAlloc(Term::Any context, Term::Any bytes) noexcept
    : Spec::Base({}, {context, bytes}, Type::Ptr(Type::IntU8(), TypeSpace::Global())), context(std::move(context)),
      bytes(std::move(bytes)) {}
uint32_t Spec::RemoteTempAlloc::id() const { return variant_id; };
size_t Spec::RemoteTempAlloc::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(context)>()(context) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(bytes)>()(bytes) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::RemoteTempAlloc Spec::RemoteTempAlloc::withContext(const Term::Any &v_) const { return Spec::RemoteTempAlloc(v_, bytes); }
Spec::RemoteTempAlloc Spec::RemoteTempAlloc::withBytes(const Term::Any &v_) const { return Spec::RemoteTempAlloc(context, v_); }
POLYREGION_EXPORT bool Spec::RemoteTempAlloc::operator==(const Spec::RemoteTempAlloc &rhs) const {
  return (this->context == rhs.context) && (this->bytes == rhs.bytes);
}
POLYREGION_EXPORT bool Spec::RemoteTempAlloc::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::RemoteTempAlloc &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::RemoteTempAlloc::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<RemoteTempAlloc>(*this)); }
Spec::Any Spec::RemoteTempAlloc::widen() const { return Any(*this); };

Spec::RemoteFree::RemoteFree(Term::Any context, Term::Any ptr) noexcept
    : Spec::Base({}, {context, ptr}, Type::Unit0()), context(std::move(context)), ptr(std::move(ptr)) {}
uint32_t Spec::RemoteFree::id() const { return variant_id; };
size_t Spec::RemoteFree::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(context)>()(context) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(ptr)>()(ptr) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::RemoteFree Spec::RemoteFree::withContext(const Term::Any &v_) const { return Spec::RemoteFree(v_, ptr); }
Spec::RemoteFree Spec::RemoteFree::withPtr(const Term::Any &v_) const { return Spec::RemoteFree(context, v_); }
POLYREGION_EXPORT bool Spec::RemoteFree::operator==(const Spec::RemoteFree &rhs) const {
  return (this->context == rhs.context) && (this->ptr == rhs.ptr);
}
POLYREGION_EXPORT bool Spec::RemoteFree::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::RemoteFree &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::RemoteFree::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<RemoteFree>(*this)); }
Spec::Any Spec::RemoteFree::widen() const { return Any(*this); };

Spec::RemoteMemcpy::RemoteMemcpy(Term::Any context, Term::Any dst, Term::Any src, Term::Any bytes, Direction::Any direction) noexcept
    : Spec::Base({}, {context, dst, src, bytes}, Type::Unit0()), context(std::move(context)), dst(std::move(dst)), src(std::move(src)),
      bytes(std::move(bytes)), direction(std::move(direction)) {}
uint32_t Spec::RemoteMemcpy::id() const { return variant_id; };
size_t Spec::RemoteMemcpy::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(context)>()(context) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(dst)>()(dst) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(src)>()(src) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(bytes)>()(bytes) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(direction)>()(direction) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::RemoteMemcpy Spec::RemoteMemcpy::withContext(const Term::Any &v_) const { return Spec::RemoteMemcpy(v_, dst, src, bytes, direction); }
Spec::RemoteMemcpy Spec::RemoteMemcpy::withDst(const Term::Any &v_) const { return Spec::RemoteMemcpy(context, v_, src, bytes, direction); }
Spec::RemoteMemcpy Spec::RemoteMemcpy::withSrc(const Term::Any &v_) const { return Spec::RemoteMemcpy(context, dst, v_, bytes, direction); }
Spec::RemoteMemcpy Spec::RemoteMemcpy::withBytes(const Term::Any &v_) const { return Spec::RemoteMemcpy(context, dst, src, v_, direction); }
Spec::RemoteMemcpy Spec::RemoteMemcpy::withDirection(const Direction::Any &v_) const {
  return Spec::RemoteMemcpy(context, dst, src, bytes, v_);
}
POLYREGION_EXPORT bool Spec::RemoteMemcpy::operator==(const Spec::RemoteMemcpy &rhs) const {
  return (this->context == rhs.context) && (this->dst == rhs.dst) && (this->src == rhs.src) && (this->bytes == rhs.bytes)
         && (this->direction == rhs.direction);
}
POLYREGION_EXPORT bool Spec::RemoteMemcpy::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::RemoteMemcpy &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::RemoteMemcpy::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<RemoteMemcpy>(*this)); }
Spec::Any Spec::RemoteMemcpy::widen() const { return Any(*this); };

Spec::RemoteSync::RemoteSync(Term::Any context) noexcept : Spec::Base({}, {context}, Type::Unit0()), context(std::move(context)) {}
uint32_t Spec::RemoteSync::id() const { return variant_id; };
size_t Spec::RemoteSync::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(context)>()(context) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Spec::RemoteSync Spec::RemoteSync::withContext(const Term::Any &v_) const { return Spec::RemoteSync(v_); }
POLYREGION_EXPORT bool Spec::RemoteSync::operator==(const Spec::RemoteSync &rhs) const { return (this->context == rhs.context); }
POLYREGION_EXPORT bool Spec::RemoteSync::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::RemoteSync &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::RemoteSync::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<RemoteSync>(*this)); }
Spec::Any Spec::RemoteSync::widen() const { return Any(*this); };

Spec::RemoteExtent::RemoteExtent(Term::Any context, Term::Any ptr, Term::Any bytes) noexcept
    : Spec::Base({}, {context, ptr, bytes}, Type::Unit0()), context(std::move(context)), ptr(std::move(ptr)), bytes(std::move(bytes)) {}
uint32_t Spec::RemoteExtent::id() const { return variant_id; };
size_t Spec::RemoteExtent::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(context)>()(context) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(ptr)>()(ptr) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(bytes)>()(bytes) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Spec::RemoteExtent Spec::RemoteExtent::withContext(const Term::Any &v_) const { return Spec::RemoteExtent(v_, ptr, bytes); }
Spec::RemoteExtent Spec::RemoteExtent::withPtr(const Term::Any &v_) const { return Spec::RemoteExtent(context, v_, bytes); }
Spec::RemoteExtent Spec::RemoteExtent::withBytes(const Term::Any &v_) const { return Spec::RemoteExtent(context, ptr, v_); }
POLYREGION_EXPORT bool Spec::RemoteExtent::operator==(const Spec::RemoteExtent &rhs) const {
  return (this->context == rhs.context) && (this->ptr == rhs.ptr) && (this->bytes == rhs.bytes);
}
POLYREGION_EXPORT bool Spec::RemoteExtent::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Spec::RemoteExtent &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Spec::RemoteExtent::operator Spec::Any() const { return std::static_pointer_cast<Base>(std::make_shared<RemoteExtent>(*this)); }
Spec::Any Spec::RemoteExtent::widen() const { return Any(*this); };

Intr::Base::Base(std::vector<Overload> overloads, std::vector<Term::Any> terms, Type::Any tpe) noexcept
    : overloads(std::move(overloads)), terms(std::move(terms)), tpe(std::move(tpe)) {}
uint32_t Intr::Any::id() const { return _v->id(); }
size_t Intr::Any::hash_code() const { return _v->hash_code(); }
std::vector<Overload> Intr::Any::overloads() const { return _v->overloads; }
std::vector<Term::Any> Intr::Any::terms() const { return _v->terms; }
Type::Any Intr::Any::tpe() const { return _v->tpe; }
bool Intr::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool Intr::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }

Intr::BNot::BNot(Term::Any x, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::IntU8()}, Type::IntU8()), Overload({Type::IntU16()}, Type::IntU16()),
                  Overload({Type::IntU32()}, Type::IntU32()), Overload({Type::IntU64()}, Type::IntU64()),
                  Overload({Type::IntS8()}, Type::IntS8()), Overload({Type::IntS16()}, Type::IntS16()),
                  Overload({Type::IntS32()}, Type::IntS32()), Overload({Type::IntS64()}, Type::IntS64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Intr::BNot::id() const { return variant_id; };
size_t Intr::BNot::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::BNot Intr::BNot::withX(const Term::Any &v_) const { return Intr::BNot(v_, rtn); }
Intr::BNot Intr::BNot::withRtn(const Type::Any &v_) const { return Intr::BNot(x, v_); }
POLYREGION_EXPORT bool Intr::BNot::operator==(const Intr::BNot &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Intr::BNot::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::BNot &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::BNot::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<BNot>(*this)); }
Intr::Any Intr::BNot::widen() const { return Any(*this); };

Intr::LogicNot::LogicNot(Term::Any x) noexcept
    : Intr::Base({Overload({Type::Bool1(), Type::Bool1()}, Type::Bool1())}, {x}, Type::Bool1()), x(std::move(x)) {}
uint32_t Intr::LogicNot::id() const { return variant_id; };
size_t Intr::LogicNot::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Intr::LogicNot Intr::LogicNot::withX(const Term::Any &v_) const { return Intr::LogicNot(v_); }
POLYREGION_EXPORT bool Intr::LogicNot::operator==(const Intr::LogicNot &rhs) const { return (this->x == rhs.x); }
POLYREGION_EXPORT bool Intr::LogicNot::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::LogicNot &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::LogicNot::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<LogicNot>(*this)); }
Intr::Any Intr::LogicNot::widen() const { return Any(*this); };

Intr::Pos::Pos(Term::Any x, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Float64()), Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()), Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()), Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()), Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Intr::Pos::id() const { return variant_id; };
size_t Intr::Pos::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::Pos Intr::Pos::withX(const Term::Any &v_) const { return Intr::Pos(v_, rtn); }
Intr::Pos Intr::Pos::withRtn(const Type::Any &v_) const { return Intr::Pos(x, v_); }
POLYREGION_EXPORT bool Intr::Pos::operator==(const Intr::Pos &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Intr::Pos::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::Pos &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::Pos::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Pos>(*this)); }
Intr::Any Intr::Pos::widen() const { return Any(*this); };

Intr::Neg::Neg(Term::Any x, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Float64()), Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()), Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()), Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()), Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Intr::Neg::id() const { return variant_id; };
size_t Intr::Neg::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::Neg Intr::Neg::withX(const Term::Any &v_) const { return Intr::Neg(v_, rtn); }
Intr::Neg Intr::Neg::withRtn(const Type::Any &v_) const { return Intr::Neg(x, v_); }
POLYREGION_EXPORT bool Intr::Neg::operator==(const Intr::Neg &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Intr::Neg::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::Neg &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::Neg::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Neg>(*this)); }
Intr::Any Intr::Neg::widen() const { return Any(*this); };

Intr::Add::Add(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Float64()), Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()), Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()), Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()), Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Intr::Add::id() const { return variant_id; };
size_t Intr::Add::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::Add Intr::Add::withX(const Term::Any &v_) const { return Intr::Add(v_, y, rtn); }
Intr::Add Intr::Add::withY(const Term::Any &v_) const { return Intr::Add(x, v_, rtn); }
Intr::Add Intr::Add::withRtn(const Type::Any &v_) const { return Intr::Add(x, y, v_); }
POLYREGION_EXPORT bool Intr::Add::operator==(const Intr::Add &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Intr::Add::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::Add &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::Add::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Add>(*this)); }
Intr::Any Intr::Add::widen() const { return Any(*this); };

Intr::Sub::Sub(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Float64()), Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()), Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()), Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()), Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Intr::Sub::id() const { return variant_id; };
size_t Intr::Sub::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::Sub Intr::Sub::withX(const Term::Any &v_) const { return Intr::Sub(v_, y, rtn); }
Intr::Sub Intr::Sub::withY(const Term::Any &v_) const { return Intr::Sub(x, v_, rtn); }
Intr::Sub Intr::Sub::withRtn(const Type::Any &v_) const { return Intr::Sub(x, y, v_); }
POLYREGION_EXPORT bool Intr::Sub::operator==(const Intr::Sub &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Intr::Sub::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::Sub &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::Sub::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Sub>(*this)); }
Intr::Any Intr::Sub::widen() const { return Any(*this); };

Intr::Mul::Mul(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Float64()), Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()), Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()), Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()), Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Intr::Mul::id() const { return variant_id; };
size_t Intr::Mul::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::Mul Intr::Mul::withX(const Term::Any &v_) const { return Intr::Mul(v_, y, rtn); }
Intr::Mul Intr::Mul::withY(const Term::Any &v_) const { return Intr::Mul(x, v_, rtn); }
Intr::Mul Intr::Mul::withRtn(const Type::Any &v_) const { return Intr::Mul(x, y, v_); }
POLYREGION_EXPORT bool Intr::Mul::operator==(const Intr::Mul &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Intr::Mul::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::Mul &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::Mul::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Mul>(*this)); }
Intr::Any Intr::Mul::widen() const { return Any(*this); };

Intr::Div::Div(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Float64()), Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()), Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()), Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()), Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Intr::Div::id() const { return variant_id; };
size_t Intr::Div::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::Div Intr::Div::withX(const Term::Any &v_) const { return Intr::Div(v_, y, rtn); }
Intr::Div Intr::Div::withY(const Term::Any &v_) const { return Intr::Div(x, v_, rtn); }
Intr::Div Intr::Div::withRtn(const Type::Any &v_) const { return Intr::Div(x, y, v_); }
POLYREGION_EXPORT bool Intr::Div::operator==(const Intr::Div &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Intr::Div::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::Div &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::Div::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Div>(*this)); }
Intr::Any Intr::Div::widen() const { return Any(*this); };

Intr::Rem::Rem(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Float64()), Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()), Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()), Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()), Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Intr::Rem::id() const { return variant_id; };
size_t Intr::Rem::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::Rem Intr::Rem::withX(const Term::Any &v_) const { return Intr::Rem(v_, y, rtn); }
Intr::Rem Intr::Rem::withY(const Term::Any &v_) const { return Intr::Rem(x, v_, rtn); }
Intr::Rem Intr::Rem::withRtn(const Type::Any &v_) const { return Intr::Rem(x, y, v_); }
POLYREGION_EXPORT bool Intr::Rem::operator==(const Intr::Rem &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Intr::Rem::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::Rem &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::Rem::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Rem>(*this)); }
Intr::Any Intr::Rem::widen() const { return Any(*this); };

Intr::Min::Min(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Float64()), Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()), Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()), Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()), Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Intr::Min::id() const { return variant_id; };
size_t Intr::Min::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::Min Intr::Min::withX(const Term::Any &v_) const { return Intr::Min(v_, y, rtn); }
Intr::Min Intr::Min::withY(const Term::Any &v_) const { return Intr::Min(x, v_, rtn); }
Intr::Min Intr::Min::withRtn(const Type::Any &v_) const { return Intr::Min(x, y, v_); }
POLYREGION_EXPORT bool Intr::Min::operator==(const Intr::Min &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Intr::Min::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::Min &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::Min::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Min>(*this)); }
Intr::Any Intr::Min::widen() const { return Any(*this); };

Intr::Max::Max(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Float64()), Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()), Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()), Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()), Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Intr::Max::id() const { return variant_id; };
size_t Intr::Max::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::Max Intr::Max::withX(const Term::Any &v_) const { return Intr::Max(v_, y, rtn); }
Intr::Max Intr::Max::withY(const Term::Any &v_) const { return Intr::Max(x, v_, rtn); }
Intr::Max Intr::Max::withRtn(const Type::Any &v_) const { return Intr::Max(x, y, v_); }
POLYREGION_EXPORT bool Intr::Max::operator==(const Intr::Max &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Intr::Max::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::Max &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::Max::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Max>(*this)); }
Intr::Any Intr::Max::widen() const { return Any(*this); };

Intr::BAnd::BAnd(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()), Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()),
                  Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()), Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()),
                  Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()), Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()),
                  Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()), Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Intr::BAnd::id() const { return variant_id; };
size_t Intr::BAnd::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::BAnd Intr::BAnd::withX(const Term::Any &v_) const { return Intr::BAnd(v_, y, rtn); }
Intr::BAnd Intr::BAnd::withY(const Term::Any &v_) const { return Intr::BAnd(x, v_, rtn); }
Intr::BAnd Intr::BAnd::withRtn(const Type::Any &v_) const { return Intr::BAnd(x, y, v_); }
POLYREGION_EXPORT bool Intr::BAnd::operator==(const Intr::BAnd &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Intr::BAnd::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::BAnd &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::BAnd::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<BAnd>(*this)); }
Intr::Any Intr::BAnd::widen() const { return Any(*this); };

Intr::BOr::BOr(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()), Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()),
                  Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()), Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()),
                  Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()), Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()),
                  Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()), Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Intr::BOr::id() const { return variant_id; };
size_t Intr::BOr::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::BOr Intr::BOr::withX(const Term::Any &v_) const { return Intr::BOr(v_, y, rtn); }
Intr::BOr Intr::BOr::withY(const Term::Any &v_) const { return Intr::BOr(x, v_, rtn); }
Intr::BOr Intr::BOr::withRtn(const Type::Any &v_) const { return Intr::BOr(x, y, v_); }
POLYREGION_EXPORT bool Intr::BOr::operator==(const Intr::BOr &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Intr::BOr::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::BOr &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::BOr::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<BOr>(*this)); }
Intr::Any Intr::BOr::widen() const { return Any(*this); };

Intr::BXor::BXor(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()), Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()),
                  Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()), Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()),
                  Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()), Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()),
                  Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()), Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Intr::BXor::id() const { return variant_id; };
size_t Intr::BXor::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::BXor Intr::BXor::withX(const Term::Any &v_) const { return Intr::BXor(v_, y, rtn); }
Intr::BXor Intr::BXor::withY(const Term::Any &v_) const { return Intr::BXor(x, v_, rtn); }
Intr::BXor Intr::BXor::withRtn(const Type::Any &v_) const { return Intr::BXor(x, y, v_); }
POLYREGION_EXPORT bool Intr::BXor::operator==(const Intr::BXor &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Intr::BXor::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::BXor &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::BXor::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<BXor>(*this)); }
Intr::Any Intr::BXor::widen() const { return Any(*this); };

Intr::BSL::BSL(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()), Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()),
                  Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()), Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()),
                  Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()), Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()),
                  Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()), Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Intr::BSL::id() const { return variant_id; };
size_t Intr::BSL::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::BSL Intr::BSL::withX(const Term::Any &v_) const { return Intr::BSL(v_, y, rtn); }
Intr::BSL Intr::BSL::withY(const Term::Any &v_) const { return Intr::BSL(x, v_, rtn); }
Intr::BSL Intr::BSL::withRtn(const Type::Any &v_) const { return Intr::BSL(x, y, v_); }
POLYREGION_EXPORT bool Intr::BSL::operator==(const Intr::BSL &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Intr::BSL::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::BSL &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::BSL::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<BSL>(*this)); }
Intr::Any Intr::BSL::widen() const { return Any(*this); };

Intr::BSR::BSR(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()), Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()),
                  Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()), Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()),
                  Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()), Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()),
                  Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()), Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Intr::BSR::id() const { return variant_id; };
size_t Intr::BSR::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::BSR Intr::BSR::withX(const Term::Any &v_) const { return Intr::BSR(v_, y, rtn); }
Intr::BSR Intr::BSR::withY(const Term::Any &v_) const { return Intr::BSR(x, v_, rtn); }
Intr::BSR Intr::BSR::withRtn(const Type::Any &v_) const { return Intr::BSR(x, y, v_); }
POLYREGION_EXPORT bool Intr::BSR::operator==(const Intr::BSR &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Intr::BSR::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::BSR &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::BSR::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<BSR>(*this)); }
Intr::Any Intr::BSR::widen() const { return Any(*this); };

Intr::BZSR::BZSR(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()), Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()),
                  Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()), Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()),
                  Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()), Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()),
                  Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()), Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Intr::BZSR::id() const { return variant_id; };
size_t Intr::BZSR::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::BZSR Intr::BZSR::withX(const Term::Any &v_) const { return Intr::BZSR(v_, y, rtn); }
Intr::BZSR Intr::BZSR::withY(const Term::Any &v_) const { return Intr::BZSR(x, v_, rtn); }
Intr::BZSR Intr::BZSR::withRtn(const Type::Any &v_) const { return Intr::BZSR(x, y, v_); }
POLYREGION_EXPORT bool Intr::BZSR::operator==(const Intr::BZSR &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Intr::BZSR::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::BZSR &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::BZSR::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<BZSR>(*this)); }
Intr::Any Intr::BZSR::widen() const { return Any(*this); };

Intr::PopCount::PopCount(Term::Any x, Type::Any rtn) noexcept
    : Intr::Base({Overload({Type::IntU8()}, Type::IntU8()), Overload({Type::IntU16()}, Type::IntU16()),
                  Overload({Type::IntU32()}, Type::IntU32()), Overload({Type::IntU64()}, Type::IntU64()),
                  Overload({Type::IntS8()}, Type::IntS8()), Overload({Type::IntS16()}, Type::IntS16()),
                  Overload({Type::IntS32()}, Type::IntS32()), Overload({Type::IntS64()}, Type::IntS64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Intr::PopCount::id() const { return variant_id; };
size_t Intr::PopCount::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::PopCount Intr::PopCount::withX(const Term::Any &v_) const { return Intr::PopCount(v_, rtn); }
Intr::PopCount Intr::PopCount::withRtn(const Type::Any &v_) const { return Intr::PopCount(x, v_); }
POLYREGION_EXPORT bool Intr::PopCount::operator==(const Intr::PopCount &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Intr::PopCount::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::PopCount &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::PopCount::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<PopCount>(*this)); }
Intr::Any Intr::PopCount::widen() const { return Any(*this); };

Intr::LogicAnd::LogicAnd(Term::Any x, Term::Any y) noexcept
    : Intr::Base({Overload({Type::Bool1(), Type::Bool1()}, Type::Bool1())}, {x, y}, Type::Bool1()), x(std::move(x)), y(std::move(y)) {}
uint32_t Intr::LogicAnd::id() const { return variant_id; };
size_t Intr::LogicAnd::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::LogicAnd Intr::LogicAnd::withX(const Term::Any &v_) const { return Intr::LogicAnd(v_, y); }
Intr::LogicAnd Intr::LogicAnd::withY(const Term::Any &v_) const { return Intr::LogicAnd(x, v_); }
POLYREGION_EXPORT bool Intr::LogicAnd::operator==(const Intr::LogicAnd &rhs) const { return (this->x == rhs.x) && (this->y == rhs.y); }
POLYREGION_EXPORT bool Intr::LogicAnd::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::LogicAnd &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::LogicAnd::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<LogicAnd>(*this)); }
Intr::Any Intr::LogicAnd::widen() const { return Any(*this); };

Intr::LogicOr::LogicOr(Term::Any x, Term::Any y) noexcept
    : Intr::Base({Overload({Type::Bool1(), Type::Bool1()}, Type::Bool1())}, {x, y}, Type::Bool1()), x(std::move(x)), y(std::move(y)) {}
uint32_t Intr::LogicOr::id() const { return variant_id; };
size_t Intr::LogicOr::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::LogicOr Intr::LogicOr::withX(const Term::Any &v_) const { return Intr::LogicOr(v_, y); }
Intr::LogicOr Intr::LogicOr::withY(const Term::Any &v_) const { return Intr::LogicOr(x, v_); }
POLYREGION_EXPORT bool Intr::LogicOr::operator==(const Intr::LogicOr &rhs) const { return (this->x == rhs.x) && (this->y == rhs.y); }
POLYREGION_EXPORT bool Intr::LogicOr::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::LogicOr &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::LogicOr::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<LogicOr>(*this)); }
Intr::Any Intr::LogicOr::widen() const { return Any(*this); };

Intr::LogicEq::LogicEq(Term::Any x, Term::Any y) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Bool1()), Overload({Type::Float32(), Type::Float32()}, Type::Bool1()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Bool1()), Overload({Type::IntU8(), Type::IntU8()}, Type::Bool1()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::Bool1()), Overload({Type::IntU32(), Type::IntU32()}, Type::Bool1()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::Bool1()), Overload({Type::IntS8(), Type::IntS8()}, Type::Bool1()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::Bool1()), Overload({Type::IntS32(), Type::IntS32()}, Type::Bool1()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::Bool1())},
                 {x, y}, Type::Bool1()),
      x(std::move(x)), y(std::move(y)) {}
uint32_t Intr::LogicEq::id() const { return variant_id; };
size_t Intr::LogicEq::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::LogicEq Intr::LogicEq::withX(const Term::Any &v_) const { return Intr::LogicEq(v_, y); }
Intr::LogicEq Intr::LogicEq::withY(const Term::Any &v_) const { return Intr::LogicEq(x, v_); }
POLYREGION_EXPORT bool Intr::LogicEq::operator==(const Intr::LogicEq &rhs) const { return (this->x == rhs.x) && (this->y == rhs.y); }
POLYREGION_EXPORT bool Intr::LogicEq::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::LogicEq &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::LogicEq::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<LogicEq>(*this)); }
Intr::Any Intr::LogicEq::widen() const { return Any(*this); };

Intr::LogicNeq::LogicNeq(Term::Any x, Term::Any y) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Bool1()), Overload({Type::Float32(), Type::Float32()}, Type::Bool1()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Bool1()), Overload({Type::IntU8(), Type::IntU8()}, Type::Bool1()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::Bool1()), Overload({Type::IntU32(), Type::IntU32()}, Type::Bool1()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::Bool1()), Overload({Type::IntS8(), Type::IntS8()}, Type::Bool1()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::Bool1()), Overload({Type::IntS32(), Type::IntS32()}, Type::Bool1()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::Bool1())},
                 {x, y}, Type::Bool1()),
      x(std::move(x)), y(std::move(y)) {}
uint32_t Intr::LogicNeq::id() const { return variant_id; };
size_t Intr::LogicNeq::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::LogicNeq Intr::LogicNeq::withX(const Term::Any &v_) const { return Intr::LogicNeq(v_, y); }
Intr::LogicNeq Intr::LogicNeq::withY(const Term::Any &v_) const { return Intr::LogicNeq(x, v_); }
POLYREGION_EXPORT bool Intr::LogicNeq::operator==(const Intr::LogicNeq &rhs) const { return (this->x == rhs.x) && (this->y == rhs.y); }
POLYREGION_EXPORT bool Intr::LogicNeq::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::LogicNeq &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::LogicNeq::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<LogicNeq>(*this)); }
Intr::Any Intr::LogicNeq::widen() const { return Any(*this); };

Intr::LogicLte::LogicLte(Term::Any x, Term::Any y) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Bool1()), Overload({Type::Float32(), Type::Float32()}, Type::Bool1()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Bool1()), Overload({Type::IntU8(), Type::IntU8()}, Type::Bool1()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::Bool1()), Overload({Type::IntU32(), Type::IntU32()}, Type::Bool1()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::Bool1()), Overload({Type::IntS8(), Type::IntS8()}, Type::Bool1()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::Bool1()), Overload({Type::IntS32(), Type::IntS32()}, Type::Bool1()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::Bool1())},
                 {x, y}, Type::Bool1()),
      x(std::move(x)), y(std::move(y)) {}
uint32_t Intr::LogicLte::id() const { return variant_id; };
size_t Intr::LogicLte::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::LogicLte Intr::LogicLte::withX(const Term::Any &v_) const { return Intr::LogicLte(v_, y); }
Intr::LogicLte Intr::LogicLte::withY(const Term::Any &v_) const { return Intr::LogicLte(x, v_); }
POLYREGION_EXPORT bool Intr::LogicLte::operator==(const Intr::LogicLte &rhs) const { return (this->x == rhs.x) && (this->y == rhs.y); }
POLYREGION_EXPORT bool Intr::LogicLte::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::LogicLte &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::LogicLte::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<LogicLte>(*this)); }
Intr::Any Intr::LogicLte::widen() const { return Any(*this); };

Intr::LogicGte::LogicGte(Term::Any x, Term::Any y) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Bool1()), Overload({Type::Float32(), Type::Float32()}, Type::Bool1()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Bool1()), Overload({Type::IntU8(), Type::IntU8()}, Type::Bool1()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::Bool1()), Overload({Type::IntU32(), Type::IntU32()}, Type::Bool1()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::Bool1()), Overload({Type::IntS8(), Type::IntS8()}, Type::Bool1()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::Bool1()), Overload({Type::IntS32(), Type::IntS32()}, Type::Bool1()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::Bool1())},
                 {x, y}, Type::Bool1()),
      x(std::move(x)), y(std::move(y)) {}
uint32_t Intr::LogicGte::id() const { return variant_id; };
size_t Intr::LogicGte::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::LogicGte Intr::LogicGte::withX(const Term::Any &v_) const { return Intr::LogicGte(v_, y); }
Intr::LogicGte Intr::LogicGte::withY(const Term::Any &v_) const { return Intr::LogicGte(x, v_); }
POLYREGION_EXPORT bool Intr::LogicGte::operator==(const Intr::LogicGte &rhs) const { return (this->x == rhs.x) && (this->y == rhs.y); }
POLYREGION_EXPORT bool Intr::LogicGte::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::LogicGte &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::LogicGte::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<LogicGte>(*this)); }
Intr::Any Intr::LogicGte::widen() const { return Any(*this); };

Intr::LogicLt::LogicLt(Term::Any x, Term::Any y) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Bool1()), Overload({Type::Float32(), Type::Float32()}, Type::Bool1()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Bool1()), Overload({Type::IntU8(), Type::IntU8()}, Type::Bool1()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::Bool1()), Overload({Type::IntU32(), Type::IntU32()}, Type::Bool1()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::Bool1()), Overload({Type::IntS8(), Type::IntS8()}, Type::Bool1()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::Bool1()), Overload({Type::IntS32(), Type::IntS32()}, Type::Bool1()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::Bool1())},
                 {x, y}, Type::Bool1()),
      x(std::move(x)), y(std::move(y)) {}
uint32_t Intr::LogicLt::id() const { return variant_id; };
size_t Intr::LogicLt::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::LogicLt Intr::LogicLt::withX(const Term::Any &v_) const { return Intr::LogicLt(v_, y); }
Intr::LogicLt Intr::LogicLt::withY(const Term::Any &v_) const { return Intr::LogicLt(x, v_); }
POLYREGION_EXPORT bool Intr::LogicLt::operator==(const Intr::LogicLt &rhs) const { return (this->x == rhs.x) && (this->y == rhs.y); }
POLYREGION_EXPORT bool Intr::LogicLt::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::LogicLt &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::LogicLt::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<LogicLt>(*this)); }
Intr::Any Intr::LogicLt::widen() const { return Any(*this); };

Intr::LogicGt::LogicGt(Term::Any x, Term::Any y) noexcept
    : Intr::Base({Overload({Type::Float16(), Type::Float16()}, Type::Bool1()), Overload({Type::Float32(), Type::Float32()}, Type::Bool1()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Bool1()), Overload({Type::IntU8(), Type::IntU8()}, Type::Bool1()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::Bool1()), Overload({Type::IntU32(), Type::IntU32()}, Type::Bool1()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::Bool1()), Overload({Type::IntS8(), Type::IntS8()}, Type::Bool1()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::Bool1()), Overload({Type::IntS32(), Type::IntS32()}, Type::Bool1()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::Bool1())},
                 {x, y}, Type::Bool1()),
      x(std::move(x)), y(std::move(y)) {}
uint32_t Intr::LogicGt::id() const { return variant_id; };
size_t Intr::LogicGt::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Intr::LogicGt Intr::LogicGt::withX(const Term::Any &v_) const { return Intr::LogicGt(v_, y); }
Intr::LogicGt Intr::LogicGt::withY(const Term::Any &v_) const { return Intr::LogicGt(x, v_); }
POLYREGION_EXPORT bool Intr::LogicGt::operator==(const Intr::LogicGt &rhs) const { return (this->x == rhs.x) && (this->y == rhs.y); }
POLYREGION_EXPORT bool Intr::LogicGt::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Intr::LogicGt &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Intr::LogicGt::operator Intr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<LogicGt>(*this)); }
Intr::Any Intr::LogicGt::widen() const { return Any(*this); };

Math::Base::Base(std::vector<Overload> overloads, std::vector<Term::Any> terms, Type::Any tpe) noexcept
    : overloads(std::move(overloads)), terms(std::move(terms)), tpe(std::move(tpe)) {}
uint32_t Math::Any::id() const { return _v->id(); }
size_t Math::Any::hash_code() const { return _v->hash_code(); }
std::vector<Overload> Math::Any::overloads() const { return _v->overloads; }
std::vector<Term::Any> Math::Any::terms() const { return _v->terms; }
Type::Any Math::Any::tpe() const { return _v->tpe; }
bool Math::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool Math::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }

Math::Abs::Abs(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Float64()), Overload({Type::IntU8(), Type::IntU8()}, Type::IntU8()),
                  Overload({Type::IntU16(), Type::IntU16()}, Type::IntU16()), Overload({Type::IntU32(), Type::IntU32()}, Type::IntU32()),
                  Overload({Type::IntU64(), Type::IntU64()}, Type::IntU64()), Overload({Type::IntS8(), Type::IntS8()}, Type::IntS8()),
                  Overload({Type::IntS16(), Type::IntS16()}, Type::IntS16()), Overload({Type::IntS32(), Type::IntS32()}, Type::IntS32()),
                  Overload({Type::IntS64(), Type::IntS64()}, Type::IntS64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Abs::id() const { return variant_id; };
size_t Math::Abs::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Abs Math::Abs::withX(const Term::Any &v_) const { return Math::Abs(v_, rtn); }
Math::Abs Math::Abs::withRtn(const Type::Any &v_) const { return Math::Abs(x, v_); }
POLYREGION_EXPORT bool Math::Abs::operator==(const Math::Abs &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Abs::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Abs &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Abs::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Abs>(*this)); }
Math::Any Math::Abs::widen() const { return Any(*this); };

Math::Sin::Sin(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Sin::id() const { return variant_id; };
size_t Math::Sin::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Sin Math::Sin::withX(const Term::Any &v_) const { return Math::Sin(v_, rtn); }
Math::Sin Math::Sin::withRtn(const Type::Any &v_) const { return Math::Sin(x, v_); }
POLYREGION_EXPORT bool Math::Sin::operator==(const Math::Sin &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Sin::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Sin &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Sin::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Sin>(*this)); }
Math::Any Math::Sin::widen() const { return Any(*this); };

Math::Cos::Cos(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Cos::id() const { return variant_id; };
size_t Math::Cos::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Cos Math::Cos::withX(const Term::Any &v_) const { return Math::Cos(v_, rtn); }
Math::Cos Math::Cos::withRtn(const Type::Any &v_) const { return Math::Cos(x, v_); }
POLYREGION_EXPORT bool Math::Cos::operator==(const Math::Cos &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Cos::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Cos &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Cos::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Cos>(*this)); }
Math::Any Math::Cos::widen() const { return Any(*this); };

Math::Tan::Tan(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Tan::id() const { return variant_id; };
size_t Math::Tan::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Tan Math::Tan::withX(const Term::Any &v_) const { return Math::Tan(v_, rtn); }
Math::Tan Math::Tan::withRtn(const Type::Any &v_) const { return Math::Tan(x, v_); }
POLYREGION_EXPORT bool Math::Tan::operator==(const Math::Tan &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Tan::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Tan &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Tan::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Tan>(*this)); }
Math::Any Math::Tan::widen() const { return Any(*this); };

Math::Asin::Asin(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Asin::id() const { return variant_id; };
size_t Math::Asin::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Asin Math::Asin::withX(const Term::Any &v_) const { return Math::Asin(v_, rtn); }
Math::Asin Math::Asin::withRtn(const Type::Any &v_) const { return Math::Asin(x, v_); }
POLYREGION_EXPORT bool Math::Asin::operator==(const Math::Asin &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Asin::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Asin &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Asin::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Asin>(*this)); }
Math::Any Math::Asin::widen() const { return Any(*this); };

Math::Acos::Acos(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Acos::id() const { return variant_id; };
size_t Math::Acos::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Acos Math::Acos::withX(const Term::Any &v_) const { return Math::Acos(v_, rtn); }
Math::Acos Math::Acos::withRtn(const Type::Any &v_) const { return Math::Acos(x, v_); }
POLYREGION_EXPORT bool Math::Acos::operator==(const Math::Acos &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Acos::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Acos &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Acos::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Acos>(*this)); }
Math::Any Math::Acos::widen() const { return Any(*this); };

Math::Atan::Atan(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Atan::id() const { return variant_id; };
size_t Math::Atan::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Atan Math::Atan::withX(const Term::Any &v_) const { return Math::Atan(v_, rtn); }
Math::Atan Math::Atan::withRtn(const Type::Any &v_) const { return Math::Atan(x, v_); }
POLYREGION_EXPORT bool Math::Atan::operator==(const Math::Atan &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Atan::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Atan &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Atan::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Atan>(*this)); }
Math::Any Math::Atan::widen() const { return Any(*this); };

Math::Sinh::Sinh(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Sinh::id() const { return variant_id; };
size_t Math::Sinh::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Sinh Math::Sinh::withX(const Term::Any &v_) const { return Math::Sinh(v_, rtn); }
Math::Sinh Math::Sinh::withRtn(const Type::Any &v_) const { return Math::Sinh(x, v_); }
POLYREGION_EXPORT bool Math::Sinh::operator==(const Math::Sinh &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Sinh::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Sinh &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Sinh::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Sinh>(*this)); }
Math::Any Math::Sinh::widen() const { return Any(*this); };

Math::Cosh::Cosh(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Cosh::id() const { return variant_id; };
size_t Math::Cosh::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Cosh Math::Cosh::withX(const Term::Any &v_) const { return Math::Cosh(v_, rtn); }
Math::Cosh Math::Cosh::withRtn(const Type::Any &v_) const { return Math::Cosh(x, v_); }
POLYREGION_EXPORT bool Math::Cosh::operator==(const Math::Cosh &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Cosh::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Cosh &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Cosh::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Cosh>(*this)); }
Math::Any Math::Cosh::widen() const { return Any(*this); };

Math::Tanh::Tanh(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Tanh::id() const { return variant_id; };
size_t Math::Tanh::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Tanh Math::Tanh::withX(const Term::Any &v_) const { return Math::Tanh(v_, rtn); }
Math::Tanh Math::Tanh::withRtn(const Type::Any &v_) const { return Math::Tanh(x, v_); }
POLYREGION_EXPORT bool Math::Tanh::operator==(const Math::Tanh &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Tanh::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Tanh &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Tanh::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Tanh>(*this)); }
Math::Any Math::Tanh::widen() const { return Any(*this); };

Math::Signum::Signum(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Signum::id() const { return variant_id; };
size_t Math::Signum::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Signum Math::Signum::withX(const Term::Any &v_) const { return Math::Signum(v_, rtn); }
Math::Signum Math::Signum::withRtn(const Type::Any &v_) const { return Math::Signum(x, v_); }
POLYREGION_EXPORT bool Math::Signum::operator==(const Math::Signum &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Signum::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Signum &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Signum::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Signum>(*this)); }
Math::Any Math::Signum::widen() const { return Any(*this); };

Math::Round::Round(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Round::id() const { return variant_id; };
size_t Math::Round::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Round Math::Round::withX(const Term::Any &v_) const { return Math::Round(v_, rtn); }
Math::Round Math::Round::withRtn(const Type::Any &v_) const { return Math::Round(x, v_); }
POLYREGION_EXPORT bool Math::Round::operator==(const Math::Round &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Round::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Round &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Round::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Round>(*this)); }
Math::Any Math::Round::widen() const { return Any(*this); };

Math::Ceil::Ceil(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Ceil::id() const { return variant_id; };
size_t Math::Ceil::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Ceil Math::Ceil::withX(const Term::Any &v_) const { return Math::Ceil(v_, rtn); }
Math::Ceil Math::Ceil::withRtn(const Type::Any &v_) const { return Math::Ceil(x, v_); }
POLYREGION_EXPORT bool Math::Ceil::operator==(const Math::Ceil &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Ceil::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Ceil &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Ceil::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Ceil>(*this)); }
Math::Any Math::Ceil::widen() const { return Any(*this); };

Math::Floor::Floor(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Floor::id() const { return variant_id; };
size_t Math::Floor::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Floor Math::Floor::withX(const Term::Any &v_) const { return Math::Floor(v_, rtn); }
Math::Floor Math::Floor::withRtn(const Type::Any &v_) const { return Math::Floor(x, v_); }
POLYREGION_EXPORT bool Math::Floor::operator==(const Math::Floor &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Floor::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Floor &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Floor::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Floor>(*this)); }
Math::Any Math::Floor::widen() const { return Any(*this); };

Math::Rint::Rint(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Rint::id() const { return variant_id; };
size_t Math::Rint::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Rint Math::Rint::withX(const Term::Any &v_) const { return Math::Rint(v_, rtn); }
Math::Rint Math::Rint::withRtn(const Type::Any &v_) const { return Math::Rint(x, v_); }
POLYREGION_EXPORT bool Math::Rint::operator==(const Math::Rint &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Rint::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Rint &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Rint::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Rint>(*this)); }
Math::Any Math::Rint::widen() const { return Any(*this); };

Math::Sqrt::Sqrt(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Sqrt::id() const { return variant_id; };
size_t Math::Sqrt::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Sqrt Math::Sqrt::withX(const Term::Any &v_) const { return Math::Sqrt(v_, rtn); }
Math::Sqrt Math::Sqrt::withRtn(const Type::Any &v_) const { return Math::Sqrt(x, v_); }
POLYREGION_EXPORT bool Math::Sqrt::operator==(const Math::Sqrt &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Sqrt::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Sqrt &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Sqrt::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Sqrt>(*this)); }
Math::Any Math::Sqrt::widen() const { return Any(*this); };

Math::Cbrt::Cbrt(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Cbrt::id() const { return variant_id; };
size_t Math::Cbrt::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Cbrt Math::Cbrt::withX(const Term::Any &v_) const { return Math::Cbrt(v_, rtn); }
Math::Cbrt Math::Cbrt::withRtn(const Type::Any &v_) const { return Math::Cbrt(x, v_); }
POLYREGION_EXPORT bool Math::Cbrt::operator==(const Math::Cbrt &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Cbrt::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Cbrt &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Cbrt::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Cbrt>(*this)); }
Math::Any Math::Cbrt::widen() const { return Any(*this); };

Math::Exp::Exp(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Exp::id() const { return variant_id; };
size_t Math::Exp::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Exp Math::Exp::withX(const Term::Any &v_) const { return Math::Exp(v_, rtn); }
Math::Exp Math::Exp::withRtn(const Type::Any &v_) const { return Math::Exp(x, v_); }
POLYREGION_EXPORT bool Math::Exp::operator==(const Math::Exp &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Exp::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Exp &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Exp::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Exp>(*this)); }
Math::Any Math::Exp::widen() const { return Any(*this); };

Math::Expm1::Expm1(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Expm1::id() const { return variant_id; };
size_t Math::Expm1::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Expm1 Math::Expm1::withX(const Term::Any &v_) const { return Math::Expm1(v_, rtn); }
Math::Expm1 Math::Expm1::withRtn(const Type::Any &v_) const { return Math::Expm1(x, v_); }
POLYREGION_EXPORT bool Math::Expm1::operator==(const Math::Expm1 &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Expm1::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Expm1 &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Expm1::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Expm1>(*this)); }
Math::Any Math::Expm1::widen() const { return Any(*this); };

Math::Log::Log(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Log::id() const { return variant_id; };
size_t Math::Log::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Log Math::Log::withX(const Term::Any &v_) const { return Math::Log(v_, rtn); }
Math::Log Math::Log::withRtn(const Type::Any &v_) const { return Math::Log(x, v_); }
POLYREGION_EXPORT bool Math::Log::operator==(const Math::Log &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Log::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Log &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Log::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Log>(*this)); }
Math::Any Math::Log::widen() const { return Any(*this); };

Math::Log1p::Log1p(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Log1p::id() const { return variant_id; };
size_t Math::Log1p::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Log1p Math::Log1p::withX(const Term::Any &v_) const { return Math::Log1p(v_, rtn); }
Math::Log1p Math::Log1p::withRtn(const Type::Any &v_) const { return Math::Log1p(x, v_); }
POLYREGION_EXPORT bool Math::Log1p::operator==(const Math::Log1p &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Log1p::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Log1p &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Log1p::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Log1p>(*this)); }
Math::Any Math::Log1p::widen() const { return Any(*this); };

Math::Log10::Log10(Term::Any x, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16()}, Type::Float16()), Overload({Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64()}, Type::Float64())},
                 {x}, rtn),
      x(std::move(x)), rtn(std::move(rtn)) {}
uint32_t Math::Log10::id() const { return variant_id; };
size_t Math::Log10::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Log10 Math::Log10::withX(const Term::Any &v_) const { return Math::Log10(v_, rtn); }
Math::Log10 Math::Log10::withRtn(const Type::Any &v_) const { return Math::Log10(x, v_); }
POLYREGION_EXPORT bool Math::Log10::operator==(const Math::Log10 &rhs) const { return (this->x == rhs.x) && (this->rtn == rhs.rtn); }
POLYREGION_EXPORT bool Math::Log10::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Log10 &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Log10::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Log10>(*this)); }
Math::Any Math::Log10::widen() const { return Any(*this); };

Math::Pow::Pow(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Float64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Math::Pow::id() const { return variant_id; };
size_t Math::Pow::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Pow Math::Pow::withX(const Term::Any &v_) const { return Math::Pow(v_, y, rtn); }
Math::Pow Math::Pow::withY(const Term::Any &v_) const { return Math::Pow(x, v_, rtn); }
Math::Pow Math::Pow::withRtn(const Type::Any &v_) const { return Math::Pow(x, y, v_); }
POLYREGION_EXPORT bool Math::Pow::operator==(const Math::Pow &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Math::Pow::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Pow &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Pow::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Pow>(*this)); }
Math::Any Math::Pow::widen() const { return Any(*this); };

Math::Atan2::Atan2(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Float64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Math::Atan2::id() const { return variant_id; };
size_t Math::Atan2::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Atan2 Math::Atan2::withX(const Term::Any &v_) const { return Math::Atan2(v_, y, rtn); }
Math::Atan2 Math::Atan2::withY(const Term::Any &v_) const { return Math::Atan2(x, v_, rtn); }
Math::Atan2 Math::Atan2::withRtn(const Type::Any &v_) const { return Math::Atan2(x, y, v_); }
POLYREGION_EXPORT bool Math::Atan2::operator==(const Math::Atan2 &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Math::Atan2::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Atan2 &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Atan2::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Atan2>(*this)); }
Math::Any Math::Atan2::widen() const { return Any(*this); };

Math::Hypot::Hypot(Term::Any x, Term::Any y, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64()}, Type::Float64())},
                 {x, y}, rtn),
      x(std::move(x)), y(std::move(y)), rtn(std::move(rtn)) {}
uint32_t Math::Hypot::id() const { return variant_id; };
size_t Math::Hypot::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Hypot Math::Hypot::withX(const Term::Any &v_) const { return Math::Hypot(v_, y, rtn); }
Math::Hypot Math::Hypot::withY(const Term::Any &v_) const { return Math::Hypot(x, v_, rtn); }
Math::Hypot Math::Hypot::withRtn(const Type::Any &v_) const { return Math::Hypot(x, y, v_); }
POLYREGION_EXPORT bool Math::Hypot::operator==(const Math::Hypot &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Math::Hypot::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Hypot &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Hypot::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Hypot>(*this)); }
Math::Any Math::Hypot::widen() const { return Any(*this); };

Math::Fma::Fma(Term::Any x, Term::Any y, Term::Any z, Type::Any rtn) noexcept
    : Math::Base({Overload({Type::Float16(), Type::Float16(), Type::Float16()}, Type::Float16()),
                  Overload({Type::Float32(), Type::Float32(), Type::Float32()}, Type::Float32()),
                  Overload({Type::Float64(), Type::Float64(), Type::Float64()}, Type::Float64())},
                 {x, y, z}, rtn),
      x(std::move(x)), y(std::move(y)), z(std::move(z)), rtn(std::move(rtn)) {}
uint32_t Math::Fma::id() const { return variant_id; };
size_t Math::Fma::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(x)>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(y)>()(y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(z)>()(z) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Math::Fma Math::Fma::withX(const Term::Any &v_) const { return Math::Fma(v_, y, z, rtn); }
Math::Fma Math::Fma::withY(const Term::Any &v_) const { return Math::Fma(x, v_, z, rtn); }
Math::Fma Math::Fma::withZ(const Term::Any &v_) const { return Math::Fma(x, y, v_, rtn); }
Math::Fma Math::Fma::withRtn(const Type::Any &v_) const { return Math::Fma(x, y, z, v_); }
POLYREGION_EXPORT bool Math::Fma::operator==(const Math::Fma &rhs) const {
  return (this->x == rhs.x) && (this->y == rhs.y) && (this->z == rhs.z) && (this->rtn == rhs.rtn);
}
POLYREGION_EXPORT bool Math::Fma::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Math::Fma &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
Math::Fma::operator Math::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Fma>(*this)); }
Math::Any Math::Fma::widen() const { return Any(*this); };

ExceptionKind::ExceptionKind(Type::Any tpe, std::string sourceName) noexcept : tpe(std::move(tpe)), sourceName(std::move(sourceName)) {}
size_t ExceptionKind::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(tpe)>()(tpe) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(sourceName)>()(sourceName) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
ExceptionKind ExceptionKind::withTpe(const Type::Any &v_) const { return ExceptionKind(v_, sourceName); }
ExceptionKind ExceptionKind::withSourceName(const std::string &v_) const { return ExceptionKind(tpe, v_); }
POLYREGION_EXPORT bool ExceptionKind::operator!=(const ExceptionKind &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool ExceptionKind::operator==(const ExceptionKind &rhs) const {
  return (tpe == rhs.tpe) && (sourceName == rhs.sourceName);
}

Handler::Handler(std::optional<ExceptionKind> caught, std::optional<Named> binder, std::vector<Stmt::Any> body) noexcept
    : caught(std::move(caught)), binder(std::move(binder)), body(std::move(body)) {}
size_t Handler::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(caught)>()(caught) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(binder)>()(binder) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(body)>()(body) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Handler Handler::withCaught(const std::optional<ExceptionKind> &v_) const { return Handler(v_, binder, body); }
Handler Handler::withBinder(const std::optional<Named> &v_) const { return Handler(caught, v_, body); }
Handler Handler::withBody(const std::vector<Stmt::Any> &v_) const { return Handler(caught, binder, v_); }
POLYREGION_EXPORT bool Handler::operator!=(const Handler &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool Handler::operator==(const Handler &rhs) const {
  return (caught == rhs.caught) && (binder == rhs.binder)
         && std::equal(body.begin(), body.end(), rhs.body.begin(), rhs.body.end(), [](auto &&l, auto &&r) { return l == r; });
}

Stmt::Base::Base() = default;
uint32_t Stmt::Any::id() const { return _v->id(); }
size_t Stmt::Any::hash_code() const { return _v->hash_code(); }
bool Stmt::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool Stmt::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool Stmt::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

Stmt::Var::Var(Named name, std::optional<Expr::Any> expr, bool isMutable) noexcept
    : name(std::move(name)), expr(std::move(expr)), isMutable(isMutable) {}
uint32_t Stmt::Var::id() const { return variant_id; };
size_t Stmt::Var::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(expr)>()(expr) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(isMutable)>()(isMutable) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Stmt::Var Stmt::Var::withName(const Named &v_) const { return Stmt::Var(v_, expr, isMutable); }
Stmt::Var Stmt::Var::withExpr(const std::optional<Expr::Any> &v_) const { return Stmt::Var(name, v_, isMutable); }
Stmt::Var Stmt::Var::withIsMutable(const bool &v_) const { return Stmt::Var(name, expr, v_); }
POLYREGION_EXPORT bool Stmt::Var::operator==(const Stmt::Var &rhs) const {
  return (this->name == rhs.name) && ((!this->expr && !rhs.expr) || (this->expr && rhs.expr && *this->expr == *rhs.expr))
         && (this->isMutable == rhs.isMutable);
}
POLYREGION_EXPORT bool Stmt::Var::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Stmt::Var &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool Stmt::Var::operator<(const Stmt::Var &rhs) const { return false; }
POLYREGION_EXPORT bool Stmt::Var::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Stmt::Var::operator Stmt::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Var>(*this)); }
Stmt::Any Stmt::Var::widen() const { return Any(*this); };

Stmt::Mut::Mut(Term::Select name, Expr::Any expr) noexcept : name(std::move(name)), expr(std::move(expr)) {}
uint32_t Stmt::Mut::id() const { return variant_id; };
size_t Stmt::Mut::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(expr)>()(expr) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Stmt::Mut Stmt::Mut::withName(const Term::Select &v_) const { return Stmt::Mut(v_, expr); }
Stmt::Mut Stmt::Mut::withExpr(const Expr::Any &v_) const { return Stmt::Mut(name, v_); }
POLYREGION_EXPORT bool Stmt::Mut::operator==(const Stmt::Mut &rhs) const { return (this->name == rhs.name) && (this->expr == rhs.expr); }
POLYREGION_EXPORT bool Stmt::Mut::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Stmt::Mut &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool Stmt::Mut::operator<(const Stmt::Mut &rhs) const { return false; }
POLYREGION_EXPORT bool Stmt::Mut::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Stmt::Mut::operator Stmt::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Mut>(*this)); }
Stmt::Any Stmt::Mut::widen() const { return Any(*this); };

Stmt::Update::Update(Term::Select lhs, Term::Any idx, Term::Any value) noexcept
    : lhs(std::move(lhs)), idx(std::move(idx)), value(std::move(value)) {}
uint32_t Stmt::Update::id() const { return variant_id; };
size_t Stmt::Update::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(lhs)>()(lhs) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(idx)>()(idx) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Stmt::Update Stmt::Update::withLhs(const Term::Select &v_) const { return Stmt::Update(v_, idx, value); }
Stmt::Update Stmt::Update::withIdx(const Term::Any &v_) const { return Stmt::Update(lhs, v_, value); }
Stmt::Update Stmt::Update::withValue(const Term::Any &v_) const { return Stmt::Update(lhs, idx, v_); }
POLYREGION_EXPORT bool Stmt::Update::operator==(const Stmt::Update &rhs) const {
  return (this->lhs == rhs.lhs) && (this->idx == rhs.idx) && (this->value == rhs.value);
}
POLYREGION_EXPORT bool Stmt::Update::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Stmt::Update &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool Stmt::Update::operator<(const Stmt::Update &rhs) const { return false; }
POLYREGION_EXPORT bool Stmt::Update::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Stmt::Update::operator Stmt::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Update>(*this)); }
Stmt::Any Stmt::Update::widen() const { return Any(*this); };

Stmt::While::While(Term::Any cond, std::vector<Stmt::Any> body) noexcept : cond(std::move(cond)), body(std::move(body)) {}
uint32_t Stmt::While::id() const { return variant_id; };
size_t Stmt::While::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(cond)>()(cond) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(body)>()(body) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Stmt::While Stmt::While::withCond(const Term::Any &v_) const { return Stmt::While(v_, body); }
Stmt::While Stmt::While::withBody(const std::vector<Stmt::Any> &v_) const { return Stmt::While(cond, v_); }
POLYREGION_EXPORT bool Stmt::While::operator==(const Stmt::While &rhs) const {
  return (this->cond == rhs.cond)
         && std::equal(this->body.begin(), this->body.end(), rhs.body.begin(), rhs.body.end(), [](auto &&l, auto &&r) { return l == r; });
}
POLYREGION_EXPORT bool Stmt::While::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Stmt::While &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool Stmt::While::operator<(const Stmt::While &rhs) const { return false; }
POLYREGION_EXPORT bool Stmt::While::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Stmt::While::operator Stmt::Any() const { return std::static_pointer_cast<Base>(std::make_shared<While>(*this)); }
Stmt::Any Stmt::While::widen() const { return Any(*this); };

Stmt::ForRange::ForRange(Named induction, Term::Any lbIncl, Term::Any ubExcl, Term::Any step, std::vector<Stmt::Any> body) noexcept
    : induction(std::move(induction)), lbIncl(std::move(lbIncl)), ubExcl(std::move(ubExcl)), step(std::move(step)), body(std::move(body)) {}
uint32_t Stmt::ForRange::id() const { return variant_id; };
size_t Stmt::ForRange::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(induction)>()(induction) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(lbIncl)>()(lbIncl) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(ubExcl)>()(ubExcl) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(step)>()(step) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(body)>()(body) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Stmt::ForRange Stmt::ForRange::withInduction(const Named &v_) const { return Stmt::ForRange(v_, lbIncl, ubExcl, step, body); }
Stmt::ForRange Stmt::ForRange::withLbIncl(const Term::Any &v_) const { return Stmt::ForRange(induction, v_, ubExcl, step, body); }
Stmt::ForRange Stmt::ForRange::withUbExcl(const Term::Any &v_) const { return Stmt::ForRange(induction, lbIncl, v_, step, body); }
Stmt::ForRange Stmt::ForRange::withStep(const Term::Any &v_) const { return Stmt::ForRange(induction, lbIncl, ubExcl, v_, body); }
Stmt::ForRange Stmt::ForRange::withBody(const std::vector<Stmt::Any> &v_) const {
  return Stmt::ForRange(induction, lbIncl, ubExcl, step, v_);
}
POLYREGION_EXPORT bool Stmt::ForRange::operator==(const Stmt::ForRange &rhs) const {
  return (this->induction == rhs.induction) && (this->lbIncl == rhs.lbIncl) && (this->ubExcl == rhs.ubExcl) && (this->step == rhs.step)
         && std::equal(this->body.begin(), this->body.end(), rhs.body.begin(), rhs.body.end(), [](auto &&l, auto &&r) { return l == r; });
}
POLYREGION_EXPORT bool Stmt::ForRange::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Stmt::ForRange &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool Stmt::ForRange::operator<(const Stmt::ForRange &rhs) const { return false; }
POLYREGION_EXPORT bool Stmt::ForRange::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Stmt::ForRange::operator Stmt::Any() const { return std::static_pointer_cast<Base>(std::make_shared<ForRange>(*this)); }
Stmt::Any Stmt::ForRange::widen() const { return Any(*this); };

Stmt::Break::Break() = default;
uint32_t Stmt::Break::id() const { return variant_id; };
size_t Stmt::Break::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Stmt::Break::operator==(const Stmt::Break &rhs) const { return true; }
POLYREGION_EXPORT bool Stmt::Break::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool Stmt::Break::operator<(const Stmt::Break &rhs) const { return false; }
POLYREGION_EXPORT bool Stmt::Break::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Stmt::Break::operator Stmt::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Break>(*this)); }
Stmt::Any Stmt::Break::widen() const { return Any(*this); };

Stmt::Cont::Cont() = default;
uint32_t Stmt::Cont::id() const { return variant_id; };
size_t Stmt::Cont::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Stmt::Cont::operator==(const Stmt::Cont &rhs) const { return true; }
POLYREGION_EXPORT bool Stmt::Cont::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool Stmt::Cont::operator<(const Stmt::Cont &rhs) const { return false; }
POLYREGION_EXPORT bool Stmt::Cont::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Stmt::Cont::operator Stmt::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Cont>(*this)); }
Stmt::Any Stmt::Cont::widen() const { return Any(*this); };

Stmt::Cond::Cond(Term::Any cond, std::vector<Stmt::Any> trueBr, std::vector<Stmt::Any> falseBr) noexcept
    : cond(std::move(cond)), trueBr(std::move(trueBr)), falseBr(std::move(falseBr)) {}
uint32_t Stmt::Cond::id() const { return variant_id; };
size_t Stmt::Cond::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(cond)>()(cond) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(trueBr)>()(trueBr) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(falseBr)>()(falseBr) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Stmt::Cond Stmt::Cond::withCond(const Term::Any &v_) const { return Stmt::Cond(v_, trueBr, falseBr); }
Stmt::Cond Stmt::Cond::withTrueBr(const std::vector<Stmt::Any> &v_) const { return Stmt::Cond(cond, v_, falseBr); }
Stmt::Cond Stmt::Cond::withFalseBr(const std::vector<Stmt::Any> &v_) const { return Stmt::Cond(cond, trueBr, v_); }
POLYREGION_EXPORT bool Stmt::Cond::operator==(const Stmt::Cond &rhs) const {
  return (this->cond == rhs.cond)
         && std::equal(this->trueBr.begin(), this->trueBr.end(), rhs.trueBr.begin(), rhs.trueBr.end(),
                       [](auto &&l, auto &&r) { return l == r; })
         && std::equal(this->falseBr.begin(), this->falseBr.end(), rhs.falseBr.begin(), rhs.falseBr.end(),
                       [](auto &&l, auto &&r) { return l == r; });
}
POLYREGION_EXPORT bool Stmt::Cond::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Stmt::Cond &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool Stmt::Cond::operator<(const Stmt::Cond &rhs) const { return false; }
POLYREGION_EXPORT bool Stmt::Cond::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Stmt::Cond::operator Stmt::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Cond>(*this)); }
Stmt::Any Stmt::Cond::widen() const { return Any(*this); };

Stmt::Return::Return(Expr::Any value) noexcept : value(std::move(value)) {}
uint32_t Stmt::Return::id() const { return variant_id; };
size_t Stmt::Return::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
Stmt::Return Stmt::Return::withValue(const Expr::Any &v_) const { return Stmt::Return(v_); }
POLYREGION_EXPORT bool Stmt::Return::operator==(const Stmt::Return &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool Stmt::Return::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Stmt::Return &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool Stmt::Return::operator<(const Stmt::Return &rhs) const { return false; }
POLYREGION_EXPORT bool Stmt::Return::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Stmt::Return::operator Stmt::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Return>(*this)); }
Stmt::Any Stmt::Return::widen() const { return Any(*this); };

Stmt::Annotated::Annotated(Stmt::Any inner, std::optional<SourcePosition> pos, std::optional<std::string> comment) noexcept
    : inner(std::move(inner)), pos(std::move(pos)), comment(std::move(comment)) {}
uint32_t Stmt::Annotated::id() const { return variant_id; };
size_t Stmt::Annotated::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(inner)>()(inner) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(pos)>()(pos) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(comment)>()(comment) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Stmt::Annotated Stmt::Annotated::withInner(const Stmt::Any &v_) const { return Stmt::Annotated(v_, pos, comment); }
Stmt::Annotated Stmt::Annotated::withPos(const std::optional<SourcePosition> &v_) const { return Stmt::Annotated(inner, v_, comment); }
Stmt::Annotated Stmt::Annotated::withComment(const std::optional<std::string> &v_) const { return Stmt::Annotated(inner, pos, v_); }
POLYREGION_EXPORT bool Stmt::Annotated::operator==(const Stmt::Annotated &rhs) const {
  return (this->inner == rhs.inner) && (this->pos == rhs.pos) && (this->comment == rhs.comment);
}
POLYREGION_EXPORT bool Stmt::Annotated::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Stmt::Annotated &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool Stmt::Annotated::operator<(const Stmt::Annotated &rhs) const { return false; }
POLYREGION_EXPORT bool Stmt::Annotated::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Stmt::Annotated::operator Stmt::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Annotated>(*this)); }
Stmt::Any Stmt::Annotated::widen() const { return Any(*this); };

Stmt::Try::Try(std::vector<Stmt::Any> body, std::vector<Handler> handlers, std::vector<Stmt::Any> fin) noexcept
    : body(std::move(body)), handlers(std::move(handlers)), fin(std::move(fin)) {}
uint32_t Stmt::Try::id() const { return variant_id; };
size_t Stmt::Try::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(body)>()(body) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(handlers)>()(handlers) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(fin)>()(fin) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Stmt::Try Stmt::Try::withBody(const std::vector<Stmt::Any> &v_) const { return Stmt::Try(v_, handlers, fin); }
Stmt::Try Stmt::Try::withHandlers(const std::vector<Handler> &v_) const { return Stmt::Try(body, v_, fin); }
Stmt::Try Stmt::Try::withFin(const std::vector<Stmt::Any> &v_) const { return Stmt::Try(body, handlers, v_); }
POLYREGION_EXPORT bool Stmt::Try::operator==(const Stmt::Try &rhs) const {
  return std::equal(this->body.begin(), this->body.end(), rhs.body.begin(), rhs.body.end(), [](auto &&l, auto &&r) { return l == r; })
         && (this->handlers == rhs.handlers)
         && std::equal(this->fin.begin(), this->fin.end(), rhs.fin.begin(), rhs.fin.end(), [](auto &&l, auto &&r) { return l == r; });
}
POLYREGION_EXPORT bool Stmt::Try::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Stmt::Try &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool Stmt::Try::operator<(const Stmt::Try &rhs) const { return false; }
POLYREGION_EXPORT bool Stmt::Try::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Stmt::Try::operator Stmt::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Try>(*this)); }
Stmt::Any Stmt::Try::widen() const { return Any(*this); };

Stmt::Raise::Raise(Term::Any value, ExceptionKind exceptionKind, std::vector<Stmt::Any> cleanup) noexcept
    : value(std::move(value)), exceptionKind(std::move(exceptionKind)), cleanup(std::move(cleanup)) {}
uint32_t Stmt::Raise::id() const { return variant_id; };
size_t Stmt::Raise::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(exceptionKind)>()(exceptionKind) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(cleanup)>()(cleanup) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Stmt::Raise Stmt::Raise::withValue(const Term::Any &v_) const { return Stmt::Raise(v_, exceptionKind, cleanup); }
Stmt::Raise Stmt::Raise::withExceptionKind(const ExceptionKind &v_) const { return Stmt::Raise(value, v_, cleanup); }
Stmt::Raise Stmt::Raise::withCleanup(const std::vector<Stmt::Any> &v_) const { return Stmt::Raise(value, exceptionKind, v_); }
POLYREGION_EXPORT bool Stmt::Raise::operator==(const Stmt::Raise &rhs) const {
  return (this->value == rhs.value) && (this->exceptionKind == rhs.exceptionKind)
         && std::equal(this->cleanup.begin(), this->cleanup.end(), rhs.cleanup.begin(), rhs.cleanup.end(),
                       [](auto &&l, auto &&r) { return l == r; });
}
POLYREGION_EXPORT bool Stmt::Raise::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const Stmt::Raise &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool Stmt::Raise::operator<(const Stmt::Raise &rhs) const { return false; }
POLYREGION_EXPORT bool Stmt::Raise::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Stmt::Raise::operator Stmt::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Raise>(*this)); }
Stmt::Any Stmt::Raise::widen() const { return Any(*this); };

Stmt::Rethrow::Rethrow() = default;
uint32_t Stmt::Rethrow::id() const { return variant_id; };
size_t Stmt::Rethrow::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool Stmt::Rethrow::operator==(const Stmt::Rethrow &rhs) const { return true; }
POLYREGION_EXPORT bool Stmt::Rethrow::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool Stmt::Rethrow::operator<(const Stmt::Rethrow &rhs) const { return false; }
POLYREGION_EXPORT bool Stmt::Rethrow::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
Stmt::Rethrow::operator Stmt::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Rethrow>(*this)); }
Stmt::Any Stmt::Rethrow::widen() const { return Any(*this); };

Signature::Signature(Sym name, std::vector<Type::Var> tpeVars, std::optional<Type::Any> receiver, std::vector<Type::Any> args,
                     std::vector<Type::Any> moduleCaptures, std::vector<Type::Any> termCaptures, Type::Any rtn) noexcept
    : name(std::move(name)), tpeVars(std::move(tpeVars)), receiver(std::move(receiver)), args(std::move(args)),
      moduleCaptures(std::move(moduleCaptures)), termCaptures(std::move(termCaptures)), rtn(std::move(rtn)) {}
size_t Signature::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(tpeVars)>()(tpeVars) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(receiver)>()(receiver) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(args)>()(args) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(moduleCaptures)>()(moduleCaptures) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(termCaptures)>()(termCaptures) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Signature Signature::withName(const Sym &v_) const { return Signature(v_, tpeVars, receiver, args, moduleCaptures, termCaptures, rtn); }
Signature Signature::withTpeVars(const std::vector<Type::Var> &v_) const {
  return Signature(name, v_, receiver, args, moduleCaptures, termCaptures, rtn);
}
Signature Signature::withReceiver(const std::optional<Type::Any> &v_) const {
  return Signature(name, tpeVars, v_, args, moduleCaptures, termCaptures, rtn);
}
Signature Signature::withArgs(const std::vector<Type::Any> &v_) const {
  return Signature(name, tpeVars, receiver, v_, moduleCaptures, termCaptures, rtn);
}
Signature Signature::withModuleCaptures(const std::vector<Type::Any> &v_) const {
  return Signature(name, tpeVars, receiver, args, v_, termCaptures, rtn);
}
Signature Signature::withTermCaptures(const std::vector<Type::Any> &v_) const {
  return Signature(name, tpeVars, receiver, args, moduleCaptures, v_, rtn);
}
Signature Signature::withRtn(const Type::Any &v_) const {
  return Signature(name, tpeVars, receiver, args, moduleCaptures, termCaptures, v_);
}
POLYREGION_EXPORT bool Signature::operator!=(const Signature &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool Signature::operator==(const Signature &rhs) const {
  return (name == rhs.name) && (tpeVars == rhs.tpeVars)
         && ((!receiver && !rhs.receiver) || (receiver && rhs.receiver && *receiver == *rhs.receiver))
         && std::equal(args.begin(), args.end(), rhs.args.begin(), rhs.args.end(), [](auto &&l, auto &&r) { return l == r; })
         && std::equal(moduleCaptures.begin(), moduleCaptures.end(), rhs.moduleCaptures.begin(), rhs.moduleCaptures.end(),
                       [](auto &&l, auto &&r) { return l == r; })
         && std::equal(termCaptures.begin(), termCaptures.end(), rhs.termCaptures.begin(), rhs.termCaptures.end(),
                       [](auto &&l, auto &&r) { return l == r; })
         && (rtn == rhs.rtn);
}

FunctionVisibility::Base::Base() = default;
uint32_t FunctionVisibility::Any::id() const { return _v->id(); }
size_t FunctionVisibility::Any::hash_code() const { return _v->hash_code(); }
bool FunctionVisibility::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool FunctionVisibility::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool FunctionVisibility::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

FunctionVisibility::Internal::Internal() = default;
uint32_t FunctionVisibility::Internal::id() const { return variant_id; };
size_t FunctionVisibility::Internal::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool FunctionVisibility::Internal::operator==(const FunctionVisibility::Internal &rhs) const { return true; }
POLYREGION_EXPORT bool FunctionVisibility::Internal::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool FunctionVisibility::Internal::operator<(const FunctionVisibility::Internal &rhs) const { return false; }
POLYREGION_EXPORT bool FunctionVisibility::Internal::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
FunctionVisibility::Internal::operator FunctionVisibility::Any() const {
  return std::static_pointer_cast<Base>(std::make_shared<Internal>(*this));
}
FunctionVisibility::Any FunctionVisibility::Internal::widen() const { return Any(*this); };

FunctionVisibility::Exported::Exported() = default;
uint32_t FunctionVisibility::Exported::id() const { return variant_id; };
size_t FunctionVisibility::Exported::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool FunctionVisibility::Exported::operator==(const FunctionVisibility::Exported &rhs) const { return true; }
POLYREGION_EXPORT bool FunctionVisibility::Exported::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool FunctionVisibility::Exported::operator<(const FunctionVisibility::Exported &rhs) const { return false; }
POLYREGION_EXPORT bool FunctionVisibility::Exported::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
FunctionVisibility::Exported::operator FunctionVisibility::Any() const {
  return std::static_pointer_cast<Base>(std::make_shared<Exported>(*this));
}
FunctionVisibility::Any FunctionVisibility::Exported::widen() const { return Any(*this); };

FunctionFpMode::Base::Base() = default;
uint32_t FunctionFpMode::Any::id() const { return _v->id(); }
size_t FunctionFpMode::Any::hash_code() const { return _v->hash_code(); }
bool FunctionFpMode::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool FunctionFpMode::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool FunctionFpMode::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

FunctionFpMode::Relaxed::Relaxed() = default;
uint32_t FunctionFpMode::Relaxed::id() const { return variant_id; };
size_t FunctionFpMode::Relaxed::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool FunctionFpMode::Relaxed::operator==(const FunctionFpMode::Relaxed &rhs) const { return true; }
POLYREGION_EXPORT bool FunctionFpMode::Relaxed::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool FunctionFpMode::Relaxed::operator<(const FunctionFpMode::Relaxed &rhs) const { return false; }
POLYREGION_EXPORT bool FunctionFpMode::Relaxed::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
FunctionFpMode::Relaxed::operator FunctionFpMode::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Relaxed>(*this)); }
FunctionFpMode::Any FunctionFpMode::Relaxed::widen() const { return Any(*this); };

FunctionFpMode::Strict::Strict() = default;
uint32_t FunctionFpMode::Strict::id() const { return variant_id; };
size_t FunctionFpMode::Strict::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool FunctionFpMode::Strict::operator==(const FunctionFpMode::Strict &rhs) const { return true; }
POLYREGION_EXPORT bool FunctionFpMode::Strict::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool FunctionFpMode::Strict::operator<(const FunctionFpMode::Strict &rhs) const { return false; }
POLYREGION_EXPORT bool FunctionFpMode::Strict::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
FunctionFpMode::Strict::operator FunctionFpMode::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Strict>(*this)); }
FunctionFpMode::Any FunctionFpMode::Strict::widen() const { return Any(*this); };

FunctionAffinity::Base::Base() = default;
uint32_t FunctionAffinity::Any::id() const { return _v->id(); }
size_t FunctionAffinity::Any::hash_code() const { return _v->hash_code(); }
bool FunctionAffinity::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool FunctionAffinity::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool FunctionAffinity::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

FunctionAffinity::Offload::Offload() = default;
uint32_t FunctionAffinity::Offload::id() const { return variant_id; };
size_t FunctionAffinity::Offload::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool FunctionAffinity::Offload::operator==(const FunctionAffinity::Offload &rhs) const { return true; }
POLYREGION_EXPORT bool FunctionAffinity::Offload::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool FunctionAffinity::Offload::operator<(const FunctionAffinity::Offload &rhs) const { return false; }
POLYREGION_EXPORT bool FunctionAffinity::Offload::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
FunctionAffinity::Offload::operator FunctionAffinity::Any() const {
  return std::static_pointer_cast<Base>(std::make_shared<Offload>(*this));
}
FunctionAffinity::Any FunctionAffinity::Offload::widen() const { return Any(*this); };

FunctionAffinity::Host::Host() = default;
uint32_t FunctionAffinity::Host::id() const { return variant_id; };
size_t FunctionAffinity::Host::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool FunctionAffinity::Host::operator==(const FunctionAffinity::Host &rhs) const { return true; }
POLYREGION_EXPORT bool FunctionAffinity::Host::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool FunctionAffinity::Host::operator<(const FunctionAffinity::Host &rhs) const { return false; }
POLYREGION_EXPORT bool FunctionAffinity::Host::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
FunctionAffinity::Host::operator FunctionAffinity::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Host>(*this)); }
FunctionAffinity::Any FunctionAffinity::Host::widen() const { return Any(*this); };

ArgAccess::Base::Base() = default;
uint32_t ArgAccess::Any::id() const { return _v->id(); }
size_t ArgAccess::Any::hash_code() const { return _v->hash_code(); }
bool ArgAccess::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool ArgAccess::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool ArgAccess::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

ArgAccess::Read::Read() = default;
uint32_t ArgAccess::Read::id() const { return variant_id; };
size_t ArgAccess::Read::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool ArgAccess::Read::operator==(const ArgAccess::Read &rhs) const { return true; }
POLYREGION_EXPORT bool ArgAccess::Read::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool ArgAccess::Read::operator<(const ArgAccess::Read &rhs) const { return false; }
POLYREGION_EXPORT bool ArgAccess::Read::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
ArgAccess::Read::operator ArgAccess::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Read>(*this)); }
ArgAccess::Any ArgAccess::Read::widen() const { return Any(*this); };

ArgAccess::Write::Write() = default;
uint32_t ArgAccess::Write::id() const { return variant_id; };
size_t ArgAccess::Write::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool ArgAccess::Write::operator==(const ArgAccess::Write &rhs) const { return true; }
POLYREGION_EXPORT bool ArgAccess::Write::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool ArgAccess::Write::operator<(const ArgAccess::Write &rhs) const { return false; }
POLYREGION_EXPORT bool ArgAccess::Write::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
ArgAccess::Write::operator ArgAccess::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Write>(*this)); }
ArgAccess::Any ArgAccess::Write::widen() const { return Any(*this); };

ArgAccess::ReadWrite::ReadWrite() = default;
uint32_t ArgAccess::ReadWrite::id() const { return variant_id; };
size_t ArgAccess::ReadWrite::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool ArgAccess::ReadWrite::operator==(const ArgAccess::ReadWrite &rhs) const { return true; }
POLYREGION_EXPORT bool ArgAccess::ReadWrite::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool ArgAccess::ReadWrite::operator<(const ArgAccess::ReadWrite &rhs) const { return false; }
POLYREGION_EXPORT bool ArgAccess::ReadWrite::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
ArgAccess::ReadWrite::operator ArgAccess::Any() const { return std::static_pointer_cast<Base>(std::make_shared<ReadWrite>(*this)); }
ArgAccess::Any ArgAccess::ReadWrite::widen() const { return Any(*this); };

ArgSizeExpr::Base::Base() = default;
uint32_t ArgSizeExpr::Any::id() const { return _v->id(); }
size_t ArgSizeExpr::Any::hash_code() const { return _v->hash_code(); }
bool ArgSizeExpr::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool ArgSizeExpr::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool ArgSizeExpr::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

ArgSizeExpr::Param::Param(int32_t index) noexcept : index(index) {}
uint32_t ArgSizeExpr::Param::id() const { return variant_id; };
size_t ArgSizeExpr::Param::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(index)>()(index) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
ArgSizeExpr::Param ArgSizeExpr::Param::withIndex(const int32_t &v_) const { return ArgSizeExpr::Param(v_); }
POLYREGION_EXPORT bool ArgSizeExpr::Param::operator==(const ArgSizeExpr::Param &rhs) const { return (this->index == rhs.index); }
POLYREGION_EXPORT bool ArgSizeExpr::Param::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const ArgSizeExpr::Param &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool ArgSizeExpr::Param::operator<(const ArgSizeExpr::Param &rhs) const { return false; }
POLYREGION_EXPORT bool ArgSizeExpr::Param::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
ArgSizeExpr::Param::operator ArgSizeExpr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Param>(*this)); }
ArgSizeExpr::Any ArgSizeExpr::Param::widen() const { return Any(*this); };

ArgSizeExpr::Const::Const(int64_t value) noexcept : value(value) {}
uint32_t ArgSizeExpr::Const::id() const { return variant_id; };
size_t ArgSizeExpr::Const::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
ArgSizeExpr::Const ArgSizeExpr::Const::withValue(const int64_t &v_) const { return ArgSizeExpr::Const(v_); }
POLYREGION_EXPORT bool ArgSizeExpr::Const::operator==(const ArgSizeExpr::Const &rhs) const { return (this->value == rhs.value); }
POLYREGION_EXPORT bool ArgSizeExpr::Const::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const ArgSizeExpr::Const &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool ArgSizeExpr::Const::operator<(const ArgSizeExpr::Const &rhs) const { return false; }
POLYREGION_EXPORT bool ArgSizeExpr::Const::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
ArgSizeExpr::Const::operator ArgSizeExpr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Const>(*this)); }
ArgSizeExpr::Any ArgSizeExpr::Const::widen() const { return Any(*this); };

ArgSizeExpr::Add::Add(ArgSizeExpr::Any lhs, ArgSizeExpr::Any rhs) noexcept : lhs(std::move(lhs)), rhs(std::move(rhs)) {}
uint32_t ArgSizeExpr::Add::id() const { return variant_id; };
size_t ArgSizeExpr::Add::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(lhs)>()(lhs) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rhs)>()(rhs) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
ArgSizeExpr::Add ArgSizeExpr::Add::withLhs(const ArgSizeExpr::Any &v_) const { return ArgSizeExpr::Add(v_, rhs); }
ArgSizeExpr::Add ArgSizeExpr::Add::withRhs(const ArgSizeExpr::Any &v_) const { return ArgSizeExpr::Add(lhs, v_); }
POLYREGION_EXPORT bool ArgSizeExpr::Add::operator==(const ArgSizeExpr::Add &rhs) const {
  return (this->lhs == rhs.lhs) && (this->rhs == rhs.rhs);
}
POLYREGION_EXPORT bool ArgSizeExpr::Add::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const ArgSizeExpr::Add &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool ArgSizeExpr::Add::operator<(const ArgSizeExpr::Add &rhs) const { return false; }
POLYREGION_EXPORT bool ArgSizeExpr::Add::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
ArgSizeExpr::Add::operator ArgSizeExpr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Add>(*this)); }
ArgSizeExpr::Any ArgSizeExpr::Add::widen() const { return Any(*this); };

ArgSizeExpr::Mul::Mul(ArgSizeExpr::Any lhs, ArgSizeExpr::Any rhs) noexcept : lhs(std::move(lhs)), rhs(std::move(rhs)) {}
uint32_t ArgSizeExpr::Mul::id() const { return variant_id; };
size_t ArgSizeExpr::Mul::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(lhs)>()(lhs) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rhs)>()(rhs) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
ArgSizeExpr::Mul ArgSizeExpr::Mul::withLhs(const ArgSizeExpr::Any &v_) const { return ArgSizeExpr::Mul(v_, rhs); }
ArgSizeExpr::Mul ArgSizeExpr::Mul::withRhs(const ArgSizeExpr::Any &v_) const { return ArgSizeExpr::Mul(lhs, v_); }
POLYREGION_EXPORT bool ArgSizeExpr::Mul::operator==(const ArgSizeExpr::Mul &rhs) const {
  return (this->lhs == rhs.lhs) && (this->rhs == rhs.rhs);
}
POLYREGION_EXPORT bool ArgSizeExpr::Mul::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const ArgSizeExpr::Mul &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool ArgSizeExpr::Mul::operator<(const ArgSizeExpr::Mul &rhs) const { return false; }
POLYREGION_EXPORT bool ArgSizeExpr::Mul::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
ArgSizeExpr::Mul::operator ArgSizeExpr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Mul>(*this)); }
ArgSizeExpr::Any ArgSizeExpr::Mul::widen() const { return Any(*this); };

ArgSizeExpr::Min::Min(ArgSizeExpr::Any lhs, ArgSizeExpr::Any rhs) noexcept : lhs(std::move(lhs)), rhs(std::move(rhs)) {}
uint32_t ArgSizeExpr::Min::id() const { return variant_id; };
size_t ArgSizeExpr::Min::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(lhs)>()(lhs) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rhs)>()(rhs) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
ArgSizeExpr::Min ArgSizeExpr::Min::withLhs(const ArgSizeExpr::Any &v_) const { return ArgSizeExpr::Min(v_, rhs); }
ArgSizeExpr::Min ArgSizeExpr::Min::withRhs(const ArgSizeExpr::Any &v_) const { return ArgSizeExpr::Min(lhs, v_); }
POLYREGION_EXPORT bool ArgSizeExpr::Min::operator==(const ArgSizeExpr::Min &rhs) const {
  return (this->lhs == rhs.lhs) && (this->rhs == rhs.rhs);
}
POLYREGION_EXPORT bool ArgSizeExpr::Min::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const ArgSizeExpr::Min &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool ArgSizeExpr::Min::operator<(const ArgSizeExpr::Min &rhs) const { return false; }
POLYREGION_EXPORT bool ArgSizeExpr::Min::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
ArgSizeExpr::Min::operator ArgSizeExpr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Min>(*this)); }
ArgSizeExpr::Any ArgSizeExpr::Min::widen() const { return Any(*this); };

ArgSizeExpr::Result::Result(ArgSizeExpr::Any bound) noexcept : bound(std::move(bound)) {}
uint32_t ArgSizeExpr::Result::id() const { return variant_id; };
size_t ArgSizeExpr::Result::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(bound)>()(bound) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
ArgSizeExpr::Result ArgSizeExpr::Result::withBound(const ArgSizeExpr::Any &v_) const { return ArgSizeExpr::Result(v_); }
POLYREGION_EXPORT bool ArgSizeExpr::Result::operator==(const ArgSizeExpr::Result &rhs) const { return (this->bound == rhs.bound); }
POLYREGION_EXPORT bool ArgSizeExpr::Result::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const ArgSizeExpr::Result &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool ArgSizeExpr::Result::operator<(const ArgSizeExpr::Result &rhs) const { return false; }
POLYREGION_EXPORT bool ArgSizeExpr::Result::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
ArgSizeExpr::Result::operator ArgSizeExpr::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Result>(*this)); }
ArgSizeExpr::Any ArgSizeExpr::Result::widen() const { return Any(*this); };

ArgExtent::Base::Base() = default;
uint32_t ArgExtent::Any::id() const { return _v->id(); }
size_t ArgExtent::Any::hash_code() const { return _v->hash_code(); }
bool ArgExtent::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool ArgExtent::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool ArgExtent::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

ArgExtent::Elements::Elements(ArgSizeExpr::Any size) noexcept : size(std::move(size)) {}
uint32_t ArgExtent::Elements::id() const { return variant_id; };
size_t ArgExtent::Elements::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(size)>()(size) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
ArgExtent::Elements ArgExtent::Elements::withSize(const ArgSizeExpr::Any &v_) const { return ArgExtent::Elements(v_); }
POLYREGION_EXPORT bool ArgExtent::Elements::operator==(const ArgExtent::Elements &rhs) const { return (this->size == rhs.size); }
POLYREGION_EXPORT bool ArgExtent::Elements::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const ArgExtent::Elements &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool ArgExtent::Elements::operator<(const ArgExtent::Elements &rhs) const { return false; }
POLYREGION_EXPORT bool ArgExtent::Elements::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
ArgExtent::Elements::operator ArgExtent::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Elements>(*this)); }
ArgExtent::Any ArgExtent::Elements::widen() const { return Any(*this); };

ArgExtent::Bytes::Bytes(ArgSizeExpr::Any size) noexcept : size(std::move(size)) {}
uint32_t ArgExtent::Bytes::id() const { return variant_id; };
size_t ArgExtent::Bytes::hash_code() const {
  size_t seed = variant_id;
  seed ^= std::hash<decltype(size)>()(size) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
ArgExtent::Bytes ArgExtent::Bytes::withSize(const ArgSizeExpr::Any &v_) const { return ArgExtent::Bytes(v_); }
POLYREGION_EXPORT bool ArgExtent::Bytes::operator==(const ArgExtent::Bytes &rhs) const { return (this->size == rhs.size); }
POLYREGION_EXPORT bool ArgExtent::Bytes::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return this->operator==(static_cast<const ArgExtent::Bytes &>(rhs_)); // NOLINT(*-pro-type-static-cast-downcast)
}
POLYREGION_EXPORT bool ArgExtent::Bytes::operator<(const ArgExtent::Bytes &rhs) const { return false; }
POLYREGION_EXPORT bool ArgExtent::Bytes::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
ArgExtent::Bytes::operator ArgExtent::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Bytes>(*this)); }
ArgExtent::Any ArgExtent::Bytes::widen() const { return Any(*this); };

ArgBoundary::ArgBoundary(ArgAccess::Any access, ArgExtent::Any extent) noexcept : access(std::move(access)), extent(std::move(extent)) {}
size_t ArgBoundary::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(access)>()(access) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(extent)>()(extent) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
ArgBoundary ArgBoundary::withAccess(const ArgAccess::Any &v_) const { return ArgBoundary(v_, extent); }
ArgBoundary ArgBoundary::withExtent(const ArgExtent::Any &v_) const { return ArgBoundary(access, v_); }
POLYREGION_EXPORT bool ArgBoundary::operator!=(const ArgBoundary &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool ArgBoundary::operator==(const ArgBoundary &rhs) const { return (access == rhs.access) && (extent == rhs.extent); }

Arg::Arg(Named named, std::optional<SourcePosition> pos, std::optional<ArgBoundary> boundary) noexcept
    : named(std::move(named)), pos(std::move(pos)), boundary(std::move(boundary)) {}
size_t Arg::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(named)>()(named) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(pos)>()(pos) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(boundary)>()(boundary) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Arg Arg::withNamed(const Named &v_) const { return Arg(v_, pos, boundary); }
Arg Arg::withPos(const std::optional<SourcePosition> &v_) const { return Arg(named, v_, boundary); }
Arg Arg::withBoundary(const std::optional<ArgBoundary> &v_) const { return Arg(named, pos, v_); }
POLYREGION_EXPORT bool Arg::operator!=(const Arg &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool Arg::operator==(const Arg &rhs) const {
  return (named == rhs.named) && (pos == rhs.pos) && (boundary == rhs.boundary);
}

FunctionDecl::FunctionDecl(Sym name, std::vector<Type::Var> tpeVars, std::optional<Arg> receiver, std::vector<Arg> args,
                           std::vector<Arg> moduleCaptures, std::vector<Arg> termCaptures, Type::Any rtn,
                           FunctionAffinity::Any affinity) noexcept
    : name(std::move(name)), tpeVars(std::move(tpeVars)), receiver(std::move(receiver)), args(std::move(args)),
      moduleCaptures(std::move(moduleCaptures)), termCaptures(std::move(termCaptures)), rtn(std::move(rtn)), affinity(std::move(affinity)) {
}
size_t FunctionDecl::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(tpeVars)>()(tpeVars) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(receiver)>()(receiver) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(args)>()(args) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(moduleCaptures)>()(moduleCaptures) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(termCaptures)>()(termCaptures) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(rtn)>()(rtn) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(affinity)>()(affinity) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
FunctionDecl FunctionDecl::withName(const Sym &v_) const {
  return FunctionDecl(v_, tpeVars, receiver, args, moduleCaptures, termCaptures, rtn, affinity);
}
FunctionDecl FunctionDecl::withTpeVars(const std::vector<Type::Var> &v_) const {
  return FunctionDecl(name, v_, receiver, args, moduleCaptures, termCaptures, rtn, affinity);
}
FunctionDecl FunctionDecl::withReceiver(const std::optional<Arg> &v_) const {
  return FunctionDecl(name, tpeVars, v_, args, moduleCaptures, termCaptures, rtn, affinity);
}
FunctionDecl FunctionDecl::withArgs(const std::vector<Arg> &v_) const {
  return FunctionDecl(name, tpeVars, receiver, v_, moduleCaptures, termCaptures, rtn, affinity);
}
FunctionDecl FunctionDecl::withModuleCaptures(const std::vector<Arg> &v_) const {
  return FunctionDecl(name, tpeVars, receiver, args, v_, termCaptures, rtn, affinity);
}
FunctionDecl FunctionDecl::withTermCaptures(const std::vector<Arg> &v_) const {
  return FunctionDecl(name, tpeVars, receiver, args, moduleCaptures, v_, rtn, affinity);
}
FunctionDecl FunctionDecl::withRtn(const Type::Any &v_) const {
  return FunctionDecl(name, tpeVars, receiver, args, moduleCaptures, termCaptures, v_, affinity);
}
FunctionDecl FunctionDecl::withAffinity(const FunctionAffinity::Any &v_) const {
  return FunctionDecl(name, tpeVars, receiver, args, moduleCaptures, termCaptures, rtn, v_);
}
POLYREGION_EXPORT bool FunctionDecl::operator!=(const FunctionDecl &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool FunctionDecl::operator==(const FunctionDecl &rhs) const {
  return (name == rhs.name) && (tpeVars == rhs.tpeVars) && (receiver == rhs.receiver) && (args == rhs.args)
         && (moduleCaptures == rhs.moduleCaptures) && (termCaptures == rhs.termCaptures) && (rtn == rhs.rtn) && (affinity == rhs.affinity);
}

CallConvention::Base::Base() = default;
uint32_t CallConvention::Any::id() const { return _v->id(); }
size_t CallConvention::Any::hash_code() const { return _v->hash_code(); }
bool CallConvention::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool CallConvention::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool CallConvention::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

CallConvention::RegularCall::RegularCall() = default;
uint32_t CallConvention::RegularCall::id() const { return variant_id; };
size_t CallConvention::RegularCall::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool CallConvention::RegularCall::operator==(const CallConvention::RegularCall &rhs) const { return true; }
POLYREGION_EXPORT bool CallConvention::RegularCall::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool CallConvention::RegularCall::operator<(const CallConvention::RegularCall &rhs) const { return false; }
POLYREGION_EXPORT bool CallConvention::RegularCall::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
CallConvention::RegularCall::operator CallConvention::Any() const {
  return std::static_pointer_cast<Base>(std::make_shared<RegularCall>(*this));
}
CallConvention::Any CallConvention::RegularCall::widen() const { return Any(*this); };

CallConvention::OffloadEntry::OffloadEntry() = default;
uint32_t CallConvention::OffloadEntry::id() const { return variant_id; };
size_t CallConvention::OffloadEntry::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool CallConvention::OffloadEntry::operator==(const CallConvention::OffloadEntry &rhs) const { return true; }
POLYREGION_EXPORT bool CallConvention::OffloadEntry::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool CallConvention::OffloadEntry::operator<(const CallConvention::OffloadEntry &rhs) const { return false; }
POLYREGION_EXPORT bool CallConvention::OffloadEntry::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
CallConvention::OffloadEntry::operator CallConvention::Any() const {
  return std::static_pointer_cast<Base>(std::make_shared<OffloadEntry>(*this));
}
CallConvention::Any CallConvention::OffloadEntry::widen() const { return Any(*this); };

Function::Function(FunctionDecl decl, std::vector<Stmt::Any> body, FunctionVisibility::Any visibility, FunctionFpMode::Any fpMode,
                   CallConvention::Any convention, std::optional<Sym> implements, std::vector<std::string> requiredCapabilities) noexcept
    : decl(std::move(decl)), body(std::move(body)), visibility(std::move(visibility)), fpMode(std::move(fpMode)),
      convention(std::move(convention)), implements(std::move(implements)), requiredCapabilities(std::move(requiredCapabilities)) {}
size_t Function::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(decl)>()(decl) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(body)>()(body) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(visibility)>()(visibility) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(fpMode)>()(fpMode) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(convention)>()(convention) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(implements)>()(implements) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(requiredCapabilities)>()(requiredCapabilities) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Function Function::withDecl(const FunctionDecl &v_) const {
  return Function(v_, body, visibility, fpMode, convention, implements, requiredCapabilities);
}
Function Function::withBody(const std::vector<Stmt::Any> &v_) const {
  return Function(decl, v_, visibility, fpMode, convention, implements, requiredCapabilities);
}
Function Function::withVisibility(const FunctionVisibility::Any &v_) const {
  return Function(decl, body, v_, fpMode, convention, implements, requiredCapabilities);
}
Function Function::withFpMode(const FunctionFpMode::Any &v_) const {
  return Function(decl, body, visibility, v_, convention, implements, requiredCapabilities);
}
Function Function::withConvention(const CallConvention::Any &v_) const {
  return Function(decl, body, visibility, fpMode, v_, implements, requiredCapabilities);
}
Function Function::withImplements(const std::optional<Sym> &v_) const {
  return Function(decl, body, visibility, fpMode, convention, v_, requiredCapabilities);
}
Function Function::withRequiredCapabilities(const std::vector<std::string> &v_) const {
  return Function(decl, body, visibility, fpMode, convention, implements, v_);
}
POLYREGION_EXPORT bool Function::operator!=(const Function &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool Function::operator==(const Function &rhs) const {
  return (decl == rhs.decl)
         && std::equal(body.begin(), body.end(), rhs.body.begin(), rhs.body.end(), [](auto &&l, auto &&r) { return l == r; })
         && (visibility == rhs.visibility) && (fpMode == rhs.fpMode) && (convention == rhs.convention) && (implements == rhs.implements)
         && (requiredCapabilities == rhs.requiredCapabilities);
}

UnionTagTest::Base::Base() = default;
uint32_t UnionTagTest::Any::id() const { return _v->id(); }
size_t UnionTagTest::Any::hash_code() const { return _v->hash_code(); }
bool UnionTagTest::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool UnionTagTest::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool UnionTagTest::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

UnionTagTest::Eq::Eq() = default;
uint32_t UnionTagTest::Eq::id() const { return variant_id; };
size_t UnionTagTest::Eq::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool UnionTagTest::Eq::operator==(const UnionTagTest::Eq &rhs) const { return true; }
POLYREGION_EXPORT bool UnionTagTest::Eq::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool UnionTagTest::Eq::operator<(const UnionTagTest::Eq &rhs) const { return false; }
POLYREGION_EXPORT bool UnionTagTest::Eq::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
UnionTagTest::Eq::operator UnionTagTest::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Eq>(*this)); }
UnionTagTest::Any UnionTagTest::Eq::widen() const { return Any(*this); };

UnionTagTest::Ne::Ne() = default;
uint32_t UnionTagTest::Ne::id() const { return variant_id; };
size_t UnionTagTest::Ne::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool UnionTagTest::Ne::operator==(const UnionTagTest::Ne &rhs) const { return true; }
POLYREGION_EXPORT bool UnionTagTest::Ne::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool UnionTagTest::Ne::operator<(const UnionTagTest::Ne &rhs) const { return false; }
POLYREGION_EXPORT bool UnionTagTest::Ne::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
UnionTagTest::Ne::operator UnionTagTest::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Ne>(*this)); }
UnionTagTest::Any UnionTagTest::Ne::widen() const { return Any(*this); };

UnionTagTest::Lt::Lt() = default;
uint32_t UnionTagTest::Lt::id() const { return variant_id; };
size_t UnionTagTest::Lt::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool UnionTagTest::Lt::operator==(const UnionTagTest::Lt &rhs) const { return true; }
POLYREGION_EXPORT bool UnionTagTest::Lt::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool UnionTagTest::Lt::operator<(const UnionTagTest::Lt &rhs) const { return false; }
POLYREGION_EXPORT bool UnionTagTest::Lt::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
UnionTagTest::Lt::operator UnionTagTest::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Lt>(*this)); }
UnionTagTest::Any UnionTagTest::Lt::widen() const { return Any(*this); };

UnionTagTest::Ge::Ge() = default;
uint32_t UnionTagTest::Ge::id() const { return variant_id; };
size_t UnionTagTest::Ge::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool UnionTagTest::Ge::operator==(const UnionTagTest::Ge &rhs) const { return true; }
POLYREGION_EXPORT bool UnionTagTest::Ge::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool UnionTagTest::Ge::operator<(const UnionTagTest::Ge &rhs) const { return false; }
POLYREGION_EXPORT bool UnionTagTest::Ge::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
UnionTagTest::Ge::operator UnionTagTest::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Ge>(*this)); }
UnionTagTest::Any UnionTagTest::Ge::widen() const { return Any(*this); };

UnionTag::UnionTag(int32_t offsetInBytes, int32_t widthInBytes, int64_t mask, int64_t value, UnionTagTest::Any test) noexcept
    : offsetInBytes(offsetInBytes), widthInBytes(widthInBytes), mask(mask), value(value), test(std::move(test)) {}
size_t UnionTag::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(offsetInBytes)>()(offsetInBytes) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(widthInBytes)>()(widthInBytes) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(mask)>()(mask) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(test)>()(test) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
UnionTag UnionTag::withOffsetInBytes(const int32_t &v_) const { return UnionTag(v_, widthInBytes, mask, value, test); }
UnionTag UnionTag::withWidthInBytes(const int32_t &v_) const { return UnionTag(offsetInBytes, v_, mask, value, test); }
UnionTag UnionTag::withMask(const int64_t &v_) const { return UnionTag(offsetInBytes, widthInBytes, v_, value, test); }
UnionTag UnionTag::withValue(const int64_t &v_) const { return UnionTag(offsetInBytes, widthInBytes, mask, v_, test); }
UnionTag UnionTag::withTest(const UnionTagTest::Any &v_) const { return UnionTag(offsetInBytes, widthInBytes, mask, value, v_); }
POLYREGION_EXPORT bool UnionTag::operator!=(const UnionTag &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool UnionTag::operator==(const UnionTag &rhs) const {
  return (offsetInBytes == rhs.offsetInBytes) && (widthInBytes == rhs.widthInBytes) && (mask == rhs.mask) && (value == rhs.value)
         && (test == rhs.test);
}

StructDef::StructDef(Sym name, std::vector<Type::Var> tpeVars, std::vector<Named> members, std::vector<Type::Struct> parents, bool isUnion,
                     std::optional<UnionTag> unionTag, std::vector<std::string> readOnlyMembers) noexcept
    : name(std::move(name)), tpeVars(std::move(tpeVars)), members(std::move(members)), parents(std::move(parents)), isUnion(isUnion),
      unionTag(std::move(unionTag)), readOnlyMembers(std::move(readOnlyMembers)) {}
size_t StructDef::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(tpeVars)>()(tpeVars) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(members)>()(members) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(parents)>()(parents) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(isUnion)>()(isUnion) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(unionTag)>()(unionTag) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(readOnlyMembers)>()(readOnlyMembers) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
StructDef StructDef::withName(const Sym &v_) const { return StructDef(v_, tpeVars, members, parents, isUnion, unionTag, readOnlyMembers); }
StructDef StructDef::withTpeVars(const std::vector<Type::Var> &v_) const {
  return StructDef(name, v_, members, parents, isUnion, unionTag, readOnlyMembers);
}
StructDef StructDef::withMembers(const std::vector<Named> &v_) const {
  return StructDef(name, tpeVars, v_, parents, isUnion, unionTag, readOnlyMembers);
}
StructDef StructDef::withParents(const std::vector<Type::Struct> &v_) const {
  return StructDef(name, tpeVars, members, v_, isUnion, unionTag, readOnlyMembers);
}
StructDef StructDef::withIsUnion(const bool &v_) const { return StructDef(name, tpeVars, members, parents, v_, unionTag, readOnlyMembers); }
StructDef StructDef::withUnionTag(const std::optional<UnionTag> &v_) const {
  return StructDef(name, tpeVars, members, parents, isUnion, v_, readOnlyMembers);
}
StructDef StructDef::withReadOnlyMembers(const std::vector<std::string> &v_) const {
  return StructDef(name, tpeVars, members, parents, isUnion, unionTag, v_);
}
POLYREGION_EXPORT bool StructDef::operator!=(const StructDef &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool StructDef::operator==(const StructDef &rhs) const {
  return (name == rhs.name) && (tpeVars == rhs.tpeVars) && (members == rhs.members) && (parents == rhs.parents) && (isUnion == rhs.isUnion)
         && (unionTag == rhs.unionTag) && (readOnlyMembers == rhs.readOnlyMembers);
}

Mirror::Mirror(Sym source, std::vector<Sym> sourceParents, StructDef structDef, std::vector<Function> functions,
               std::vector<StructDef> dependencies) noexcept
    : source(std::move(source)), sourceParents(std::move(sourceParents)), structDef(std::move(structDef)), functions(std::move(functions)),
      dependencies(std::move(dependencies)) {}
size_t Mirror::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(source)>()(source) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(sourceParents)>()(sourceParents) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(structDef)>()(structDef) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(functions)>()(functions) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(dependencies)>()(dependencies) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Mirror Mirror::withSource(const Sym &v_) const { return Mirror(v_, sourceParents, structDef, functions, dependencies); }
Mirror Mirror::withSourceParents(const std::vector<Sym> &v_) const { return Mirror(source, v_, structDef, functions, dependencies); }
Mirror Mirror::withStructDef(const StructDef &v_) const { return Mirror(source, sourceParents, v_, functions, dependencies); }
Mirror Mirror::withFunctions(const std::vector<Function> &v_) const { return Mirror(source, sourceParents, structDef, v_, dependencies); }
Mirror Mirror::withDependencies(const std::vector<StructDef> &v_) const { return Mirror(source, sourceParents, structDef, functions, v_); }
POLYREGION_EXPORT bool Mirror::operator!=(const Mirror &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool Mirror::operator==(const Mirror &rhs) const {
  return (source == rhs.source) && (sourceParents == rhs.sourceParents) && (structDef == rhs.structDef) && (functions == rhs.functions)
         && (dependencies == rhs.dependencies);
}

PassPhase::Base::Base() = default;
uint32_t PassPhase::Any::id() const { return _v->id(); }
size_t PassPhase::Any::hash_code() const { return _v->hash_code(); }
bool PassPhase::Any::operator==(const Any &rhs) const { return _v->operator==(*rhs._v); }
bool PassPhase::Any::operator!=(const Any &rhs) const { return !_v->operator==(*rhs._v); }
bool PassPhase::Any::operator<(const Any &rhs) const { return _v->operator<(*rhs._v); };

PassPhase::Initial::Initial() = default;
uint32_t PassPhase::Initial::id() const { return variant_id; };
size_t PassPhase::Initial::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool PassPhase::Initial::operator==(const PassPhase::Initial &rhs) const { return true; }
POLYREGION_EXPORT bool PassPhase::Initial::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool PassPhase::Initial::operator<(const PassPhase::Initial &rhs) const { return false; }
POLYREGION_EXPORT bool PassPhase::Initial::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
PassPhase::Initial::operator PassPhase::Any() const { return std::static_pointer_cast<Base>(std::make_shared<Initial>(*this)); }
PassPhase::Any PassPhase::Initial::widen() const { return Any(*this); };

PassPhase::PostMono::PostMono() = default;
uint32_t PassPhase::PostMono::id() const { return variant_id; };
size_t PassPhase::PostMono::hash_code() const { return variant_id; }
POLYREGION_EXPORT bool PassPhase::PostMono::operator==(const PassPhase::PostMono &rhs) const { return true; }
POLYREGION_EXPORT bool PassPhase::PostMono::operator==(const Base &rhs_) const {
  if (rhs_.id() != variant_id) return false;
  return true;
}
POLYREGION_EXPORT bool PassPhase::PostMono::operator<(const PassPhase::PostMono &rhs) const { return false; }
POLYREGION_EXPORT bool PassPhase::PostMono::operator<(const Base &rhs_) const { return variant_id < rhs_.id(); }
PassPhase::PostMono::operator PassPhase::Any() const { return std::static_pointer_cast<Base>(std::make_shared<PostMono>(*this)); }
PassPhase::Any PassPhase::PostMono::widen() const { return Any(*this); };

MetaEntry::MetaEntry(std::string key, std::string value) noexcept : key(std::move(key)), value(std::move(value)) {}
size_t MetaEntry::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(key)>()(key) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
MetaEntry MetaEntry::withKey(const std::string &v_) const { return MetaEntry(v_, value); }
MetaEntry MetaEntry::withValue(const std::string &v_) const { return MetaEntry(key, v_); }
POLYREGION_EXPORT bool MetaEntry::operator!=(const MetaEntry &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool MetaEntry::operator==(const MetaEntry &rhs) const { return (key == rhs.key) && (value == rhs.value); }

Program::Program(std::optional<Function> entry, std::vector<Function> functions, std::vector<StructDef> defs, PassPhase::Any phase,
                 std::vector<MetaEntry> metadata) noexcept
    : entry(std::move(entry)), functions(std::move(functions)), defs(std::move(defs)), phase(std::move(phase)),
      metadata(std::move(metadata)) {}
size_t Program::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(entry)>()(entry) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(functions)>()(functions) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(defs)>()(defs) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(phase)>()(phase) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(metadata)>()(metadata) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Program Program::withEntry(const std::optional<Function> &v_) const { return Program(v_, functions, defs, phase, metadata); }
Program Program::withFunctions(const std::vector<Function> &v_) const { return Program(entry, v_, defs, phase, metadata); }
Program Program::withDefs(const std::vector<StructDef> &v_) const { return Program(entry, functions, v_, phase, metadata); }
Program Program::withPhase(const PassPhase::Any &v_) const { return Program(entry, functions, defs, v_, metadata); }
Program Program::withMetadata(const std::vector<MetaEntry> &v_) const { return Program(entry, functions, defs, phase, v_); }
POLYREGION_EXPORT bool Program::operator!=(const Program &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool Program::operator==(const Program &rhs) const {
  return (entry == rhs.entry) && (functions == rhs.functions) && (defs == rhs.defs) && (phase == rhs.phase) && (metadata == rhs.metadata);
}

StructLayoutMember::StructLayoutMember(Named name, int64_t offsetInBytes, int64_t sizeInBytes) noexcept
    : name(std::move(name)), offsetInBytes(offsetInBytes), sizeInBytes(sizeInBytes) {}
size_t StructLayoutMember::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(offsetInBytes)>()(offsetInBytes) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(sizeInBytes)>()(sizeInBytes) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
StructLayoutMember StructLayoutMember::withName(const Named &v_) const { return StructLayoutMember(v_, offsetInBytes, sizeInBytes); }
StructLayoutMember StructLayoutMember::withOffsetInBytes(const int64_t &v_) const { return StructLayoutMember(name, v_, sizeInBytes); }
StructLayoutMember StructLayoutMember::withSizeInBytes(const int64_t &v_) const { return StructLayoutMember(name, offsetInBytes, v_); }
POLYREGION_EXPORT bool StructLayoutMember::operator!=(const StructLayoutMember &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool StructLayoutMember::operator==(const StructLayoutMember &rhs) const {
  return (name == rhs.name) && (offsetInBytes == rhs.offsetInBytes) && (sizeInBytes == rhs.sizeInBytes);
}

StructLayout::StructLayout(std::string name, int64_t sizeInBytes, int64_t alignment, std::vector<StructLayoutMember> members) noexcept
    : name(std::move(name)), sizeInBytes(sizeInBytes), alignment(alignment), members(std::move(members)) {}
size_t StructLayout::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(sizeInBytes)>()(sizeInBytes) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(alignment)>()(alignment) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(members)>()(members) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
StructLayout StructLayout::withName(const std::string &v_) const { return StructLayout(v_, sizeInBytes, alignment, members); }
StructLayout StructLayout::withSizeInBytes(const int64_t &v_) const { return StructLayout(name, v_, alignment, members); }
StructLayout StructLayout::withAlignment(const int64_t &v_) const { return StructLayout(name, sizeInBytes, v_, members); }
StructLayout StructLayout::withMembers(const std::vector<StructLayoutMember> &v_) const {
  return StructLayout(name, sizeInBytes, alignment, v_);
}
POLYREGION_EXPORT bool StructLayout::operator!=(const StructLayout &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool StructLayout::operator==(const StructLayout &rhs) const {
  return (name == rhs.name) && (sizeInBytes == rhs.sizeInBytes) && (alignment == rhs.alignment) && (members == rhs.members);
}

CompileEvent::CompileEvent(int64_t epochMillis, int64_t elapsedNanos, std::string name, std::string data,
                           std::vector<CompileEvent> items) noexcept
    : epochMillis(epochMillis), elapsedNanos(elapsedNanos), name(std::move(name)), data(std::move(data)), items(std::move(items)) {}
size_t CompileEvent::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(epochMillis)>()(epochMillis) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(elapsedNanos)>()(elapsedNanos) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(data)>()(data) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(items)>()(items) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
CompileEvent CompileEvent::withEpochMillis(const int64_t &v_) const { return CompileEvent(v_, elapsedNanos, name, data, items); }
CompileEvent CompileEvent::withElapsedNanos(const int64_t &v_) const { return CompileEvent(epochMillis, v_, name, data, items); }
CompileEvent CompileEvent::withName(const std::string &v_) const { return CompileEvent(epochMillis, elapsedNanos, v_, data, items); }
CompileEvent CompileEvent::withData(const std::string &v_) const { return CompileEvent(epochMillis, elapsedNanos, name, v_, items); }
CompileEvent CompileEvent::withItems(const std::vector<CompileEvent> &v_) const {
  return CompileEvent(epochMillis, elapsedNanos, name, data, v_);
}
POLYREGION_EXPORT bool CompileEvent::operator!=(const CompileEvent &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool CompileEvent::operator==(const CompileEvent &rhs) const {
  return (epochMillis == rhs.epochMillis) && (elapsedNanos == rhs.elapsedNanos) && (name == rhs.name) && (data == rhs.data)
         && (items == rhs.items);
}

PassArg::PassArg(std::string name, std::string value) noexcept : name(std::move(name)), value(std::move(value)) {}
size_t PassArg::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(value)>()(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
PassArg PassArg::withName(const std::string &v_) const { return PassArg(v_, value); }
PassArg PassArg::withValue(const std::string &v_) const { return PassArg(name, v_); }
POLYREGION_EXPORT bool PassArg::operator!=(const PassArg &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool PassArg::operator==(const PassArg &rhs) const { return (name == rhs.name) && (value == rhs.value); }

PassSpec::PassSpec(std::string name, std::vector<PassArg> args) noexcept : name(std::move(name)), args(std::move(args)) {}
size_t PassSpec::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(args)>()(args) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
PassSpec PassSpec::withName(const std::string &v_) const { return PassSpec(v_, args); }
PassSpec PassSpec::withArgs(const std::vector<PassArg> &v_) const { return PassSpec(name, v_); }
POLYREGION_EXPORT bool PassSpec::operator!=(const PassSpec &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool PassSpec::operator==(const PassSpec &rhs) const { return (name == rhs.name) && (args == rhs.args); }

PassPipeline::PassPipeline(std::vector<PassSpec> steps) noexcept : steps(std::move(steps)) {}
size_t PassPipeline::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(steps)>()(steps) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
PassPipeline PassPipeline::withSteps(const std::vector<PassSpec> &v_) const { return PassPipeline(v_); }
POLYREGION_EXPORT bool PassPipeline::operator!=(const PassPipeline &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool PassPipeline::operator==(const PassPipeline &rhs) const { return (steps == rhs.steps); }

PassRunResult::PassRunResult(Program program, CompileEvent event) noexcept : program(std::move(program)), event(std::move(event)) {}
size_t PassRunResult::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(program)>()(program) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(event)>()(event) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
PassRunResult PassRunResult::withProgram(const Program &v_) const { return PassRunResult(v_, event); }
PassRunResult PassRunResult::withEvent(const CompileEvent &v_) const { return PassRunResult(program, v_); }
POLYREGION_EXPORT bool PassRunResult::operator!=(const PassRunResult &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool PassRunResult::operator==(const PassRunResult &rhs) const {
  return (program == rhs.program) && (event == rhs.event);
}

CompileResult::CompileResult(std::optional<std::vector<int8_t>> binary, std::vector<std::string> features, std::vector<CompileEvent> events,
                             std::vector<StructLayout> layouts, std::string messages, std::vector<Named> entryArgs,
                             std::vector<std::string> scratch) noexcept
    : binary(std::move(binary)), features(std::move(features)), events(std::move(events)), layouts(std::move(layouts)),
      messages(std::move(messages)), entryArgs(std::move(entryArgs)), scratch(std::move(scratch)) {}
size_t CompileResult::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(binary)>()(binary) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(features)>()(features) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(events)>()(events) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(layouts)>()(layouts) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(messages)>()(messages) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(entryArgs)>()(entryArgs) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(scratch)>()(scratch) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
CompileResult CompileResult::withBinary(const std::optional<std::vector<int8_t>> &v_) const {
  return CompileResult(v_, features, events, layouts, messages, entryArgs, scratch);
}
CompileResult CompileResult::withFeatures(const std::vector<std::string> &v_) const {
  return CompileResult(binary, v_, events, layouts, messages, entryArgs, scratch);
}
CompileResult CompileResult::withEvents(const std::vector<CompileEvent> &v_) const {
  return CompileResult(binary, features, v_, layouts, messages, entryArgs, scratch);
}
CompileResult CompileResult::withLayouts(const std::vector<StructLayout> &v_) const {
  return CompileResult(binary, features, events, v_, messages, entryArgs, scratch);
}
CompileResult CompileResult::withMessages(const std::string &v_) const {
  return CompileResult(binary, features, events, layouts, v_, entryArgs, scratch);
}
CompileResult CompileResult::withEntryArgs(const std::vector<Named> &v_) const {
  return CompileResult(binary, features, events, layouts, messages, v_, scratch);
}
CompileResult CompileResult::withScratch(const std::vector<std::string> &v_) const {
  return CompileResult(binary, features, events, layouts, messages, entryArgs, v_);
}
POLYREGION_EXPORT bool CompileResult::operator!=(const CompileResult &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool CompileResult::operator==(const CompileResult &rhs) const {
  return (binary == rhs.binary) && (features == rhs.features) && (events == rhs.events) && (layouts == rhs.layouts)
         && (messages == rhs.messages) && (entryArgs == rhs.entryArgs) && (scratch == rhs.scratch);
}

Interface::Interface(Sym name, std::vector<FunctionDecl> declarations, std::vector<MetaEntry> metadata) noexcept
    : name(std::move(name)), declarations(std::move(declarations)), metadata(std::move(metadata)) {}
size_t Interface::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(declarations)>()(declarations) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(metadata)>()(metadata) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Interface Interface::withName(const Sym &v_) const { return Interface(v_, declarations, metadata); }
Interface Interface::withDeclarations(const std::vector<FunctionDecl> &v_) const { return Interface(name, v_, metadata); }
Interface Interface::withMetadata(const std::vector<MetaEntry> &v_) const { return Interface(name, declarations, v_); }
POLYREGION_EXPORT bool Interface::operator!=(const Interface &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool Interface::operator==(const Interface &rhs) const {
  return (name == rhs.name) && (declarations == rhs.declarations) && (metadata == rhs.metadata);
}

Package::Package(Interface interface, Program program) noexcept : interface(std::move(interface)), program(std::move(program)) {}
size_t Package::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(interface)>()(interface) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(program)>()(program) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
Package Package::withInterface(const Interface &v_) const { return Package(v_, program); }
Package Package::withProgram(const Program &v_) const { return Package(interface, v_); }
POLYREGION_EXPORT bool Package::operator!=(const Package &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool Package::operator==(const Package &rhs) const { return (interface == rhs.interface) && (program == rhs.program); }

ProgramTypeSize::ProgramTypeSize(Type::Any tpe, int32_t sizeInBytes) noexcept : tpe(std::move(tpe)), sizeInBytes(sizeInBytes) {}
size_t ProgramTypeSize::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(tpe)>()(tpe) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(sizeInBytes)>()(sizeInBytes) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
ProgramTypeSize ProgramTypeSize::withTpe(const Type::Any &v_) const { return ProgramTypeSize(v_, sizeInBytes); }
ProgramTypeSize ProgramTypeSize::withSizeInBytes(const int32_t &v_) const { return ProgramTypeSize(tpe, v_); }
POLYREGION_EXPORT bool ProgramTypeSize::operator!=(const ProgramTypeSize &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool ProgramTypeSize::operator==(const ProgramTypeSize &rhs) const {
  return (tpe == rhs.tpe) && (sizeInBytes == rhs.sizeInBytes);
}

ProgramLinkRequest::ProgramLinkRequest(std::vector<Package> packages, Program consumer, std::vector<std::string> capabilities,
                                       std::vector<ProgramTypeSize> typeSizes, std::optional<int32_t> stackDepth,
                                       bool logicalAddressing) noexcept
    : packages(std::move(packages)), consumer(std::move(consumer)), capabilities(std::move(capabilities)), typeSizes(std::move(typeSizes)),
      stackDepth(stackDepth), logicalAddressing(logicalAddressing) {}
size_t ProgramLinkRequest::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(packages)>()(packages) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(consumer)>()(consumer) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(capabilities)>()(capabilities) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(typeSizes)>()(typeSizes) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(stackDepth)>()(stackDepth) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(logicalAddressing)>()(logicalAddressing) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
ProgramLinkRequest ProgramLinkRequest::withPackages(const std::vector<Package> &v_) const {
  return ProgramLinkRequest(v_, consumer, capabilities, typeSizes, stackDepth, logicalAddressing);
}
ProgramLinkRequest ProgramLinkRequest::withConsumer(const Program &v_) const {
  return ProgramLinkRequest(packages, v_, capabilities, typeSizes, stackDepth, logicalAddressing);
}
ProgramLinkRequest ProgramLinkRequest::withCapabilities(const std::vector<std::string> &v_) const {
  return ProgramLinkRequest(packages, consumer, v_, typeSizes, stackDepth, logicalAddressing);
}
ProgramLinkRequest ProgramLinkRequest::withTypeSizes(const std::vector<ProgramTypeSize> &v_) const {
  return ProgramLinkRequest(packages, consumer, capabilities, v_, stackDepth, logicalAddressing);
}
ProgramLinkRequest ProgramLinkRequest::withStackDepth(const std::optional<int32_t> &v_) const {
  return ProgramLinkRequest(packages, consumer, capabilities, typeSizes, v_, logicalAddressing);
}
ProgramLinkRequest ProgramLinkRequest::withLogicalAddressing(const bool &v_) const {
  return ProgramLinkRequest(packages, consumer, capabilities, typeSizes, stackDepth, v_);
}
POLYREGION_EXPORT bool ProgramLinkRequest::operator!=(const ProgramLinkRequest &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool ProgramLinkRequest::operator==(const ProgramLinkRequest &rhs) const {
  return (packages == rhs.packages) && (consumer == rhs.consumer) && (capabilities == rhs.capabilities) && (typeSizes == rhs.typeSizes)
         && (stackDepth == rhs.stackDepth) && (logicalAddressing == rhs.logicalAddressing);
}

PackageFragment::PackageFragment(std::string identity, Program program) noexcept
    : identity(std::move(identity)), program(std::move(program)) {}
size_t PackageFragment::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(identity)>()(identity) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(program)>()(program) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
PackageFragment PackageFragment::withIdentity(const std::string &v_) const { return PackageFragment(v_, program); }
PackageFragment PackageFragment::withProgram(const Program &v_) const { return PackageFragment(identity, v_); }
POLYREGION_EXPORT bool PackageFragment::operator!=(const PackageFragment &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool PackageFragment::operator==(const PackageFragment &rhs) const {
  return (identity == rhs.identity) && (program == rhs.program);
}

PackageLinkRequest::PackageLinkRequest(Interface interface, std::vector<PackageFragment> fragments, std::vector<std::string> capabilities,
                                       bool pruneUnimplementedDeclarations) noexcept
    : interface(std::move(interface)), fragments(std::move(fragments)), capabilities(std::move(capabilities)),
      pruneUnimplementedDeclarations(pruneUnimplementedDeclarations) {}
size_t PackageLinkRequest::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(interface)>()(interface) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(fragments)>()(fragments) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(capabilities)>()(capabilities) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(pruneUnimplementedDeclarations)>()(pruneUnimplementedDeclarations) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
PackageLinkRequest PackageLinkRequest::withInterface(const Interface &v_) const {
  return PackageLinkRequest(v_, fragments, capabilities, pruneUnimplementedDeclarations);
}
PackageLinkRequest PackageLinkRequest::withFragments(const std::vector<PackageFragment> &v_) const {
  return PackageLinkRequest(interface, v_, capabilities, pruneUnimplementedDeclarations);
}
PackageLinkRequest PackageLinkRequest::withCapabilities(const std::vector<std::string> &v_) const {
  return PackageLinkRequest(interface, fragments, v_, pruneUnimplementedDeclarations);
}
PackageLinkRequest PackageLinkRequest::withPruneUnimplementedDeclarations(const bool &v_) const {
  return PackageLinkRequest(interface, fragments, capabilities, v_);
}
POLYREGION_EXPORT bool PackageLinkRequest::operator!=(const PackageLinkRequest &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool PackageLinkRequest::operator==(const PackageLinkRequest &rhs) const {
  return (interface == rhs.interface) && (fragments == rhs.fragments) && (capabilities == rhs.capabilities)
         && (pruneUnimplementedDeclarations == rhs.pruneUnimplementedDeclarations);
}

CompileModule::CompileModule(std::string moduleName, int32_t format, int32_t kind, int32_t target, std::vector<std::string> features,
                             std::vector<int8_t> image) noexcept
    : moduleName(std::move(moduleName)), format(format), kind(kind), target(target), features(std::move(features)),
      image(std::move(image)) {}
size_t CompileModule::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(moduleName)>()(moduleName) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(format)>()(format) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(kind)>()(kind) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(target)>()(target) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(features)>()(features) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(image)>()(image) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
CompileModule CompileModule::withModuleName(const std::string &v_) const {
  return CompileModule(v_, format, kind, target, features, image);
}
CompileModule CompileModule::withFormat(const int32_t &v_) const { return CompileModule(moduleName, v_, kind, target, features, image); }
CompileModule CompileModule::withKind(const int32_t &v_) const { return CompileModule(moduleName, format, v_, target, features, image); }
CompileModule CompileModule::withTarget(const int32_t &v_) const { return CompileModule(moduleName, format, kind, v_, features, image); }
CompileModule CompileModule::withFeatures(const std::vector<std::string> &v_) const {
  return CompileModule(moduleName, format, kind, target, v_, image);
}
CompileModule CompileModule::withImage(const std::vector<int8_t> &v_) const {
  return CompileModule(moduleName, format, kind, target, features, v_);
}
POLYREGION_EXPORT bool CompileModule::operator!=(const CompileModule &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool CompileModule::operator==(const CompileModule &rhs) const {
  return (moduleName == rhs.moduleName) && (format == rhs.format) && (kind == rhs.kind) && (target == rhs.target)
         && (features == rhs.features) && (image == rhs.image);
}

CompileRoot::CompileRoot(std::string name, std::vector<std::string> modules, std::vector<std::string> implementations,
                         std::vector<std::string> unfit) noexcept
    : name(std::move(name)), modules(std::move(modules)), implementations(std::move(implementations)), unfit(std::move(unfit)) {}
size_t CompileRoot::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(name)>()(name) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(modules)>()(modules) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(implementations)>()(implementations) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(unfit)>()(unfit) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
CompileRoot CompileRoot::withName(const std::string &v_) const { return CompileRoot(v_, modules, implementations, unfit); }
CompileRoot CompileRoot::withModules(const std::vector<std::string> &v_) const { return CompileRoot(name, v_, implementations, unfit); }
CompileRoot CompileRoot::withImplementations(const std::vector<std::string> &v_) const { return CompileRoot(name, modules, v_, unfit); }
CompileRoot CompileRoot::withUnfit(const std::vector<std::string> &v_) const { return CompileRoot(name, modules, implementations, v_); }
POLYREGION_EXPORT bool CompileRoot::operator!=(const CompileRoot &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool CompileRoot::operator==(const CompileRoot &rhs) const {
  return (name == rhs.name) && (modules == rhs.modules) && (implementations == rhs.implementations) && (unfit == rhs.unfit);
}

CompileBundle::CompileBundle(std::vector<int8_t> hostObject, std::vector<CompileModule> remoteModules,
                             std::vector<std::string> implementations, std::vector<std::string> unfit,
                             std::vector<CompileRoot> roots) noexcept
    : hostObject(std::move(hostObject)), remoteModules(std::move(remoteModules)), implementations(std::move(implementations)),
      unfit(std::move(unfit)), roots(std::move(roots)) {}
size_t CompileBundle::hash_code() const {
  size_t seed = 0;
  seed ^= std::hash<decltype(hostObject)>()(hostObject) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(remoteModules)>()(remoteModules) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(implementations)>()(implementations) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(unfit)>()(unfit) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  seed ^= std::hash<decltype(roots)>()(roots) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
  return seed;
}
CompileBundle CompileBundle::withHostObject(const std::vector<int8_t> &v_) const {
  return CompileBundle(v_, remoteModules, implementations, unfit, roots);
}
CompileBundle CompileBundle::withRemoteModules(const std::vector<CompileModule> &v_) const {
  return CompileBundle(hostObject, v_, implementations, unfit, roots);
}
CompileBundle CompileBundle::withImplementations(const std::vector<std::string> &v_) const {
  return CompileBundle(hostObject, remoteModules, v_, unfit, roots);
}
CompileBundle CompileBundle::withUnfit(const std::vector<std::string> &v_) const {
  return CompileBundle(hostObject, remoteModules, implementations, v_, roots);
}
CompileBundle CompileBundle::withRoots(const std::vector<CompileRoot> &v_) const {
  return CompileBundle(hostObject, remoteModules, implementations, unfit, v_);
}
POLYREGION_EXPORT bool CompileBundle::operator!=(const CompileBundle &rhs) const { return !(*this == rhs); }
POLYREGION_EXPORT bool CompileBundle::operator==(const CompileBundle &rhs) const {
  return (hostObject == rhs.hostObject) && (remoteModules == rhs.remoteModules) && (implementations == rhs.implementations)
         && (unfit == rhs.unfit) && (roots == rhs.roots);
}

} // namespace polyregion::polyast

std::size_t std::hash<polyregion::polyast::Sym>::operator()(const polyregion::polyast::Sym &x) const noexcept { return x.hash_code(); }
std::size_t std::hash<polyregion::polyast::SourcePosition>::operator()(const polyregion::polyast::SourcePosition &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Origin>::operator()(const polyregion::polyast::Origin &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Named>::operator()(const polyregion::polyast::Named &x) const noexcept { return x.hash_code(); }
std::size_t std::hash<polyregion::polyast::TypeKind::Any>::operator()(const polyregion::polyast::TypeKind::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::TypeKind::None>::operator()(const polyregion::polyast::TypeKind::None &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::TypeKind::Ref>::operator()(const polyregion::polyast::TypeKind::Ref &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::TypeKind::Integral>::operator()(const polyregion::polyast::TypeKind::Integral &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::TypeKind::Fractional>::operator()(const polyregion::polyast::TypeKind::Fractional &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::TypeSpace::Any>::operator()(const polyregion::polyast::TypeSpace::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::TypeSpace::Global>::operator()(const polyregion::polyast::TypeSpace::Global &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::TypeSpace::Local>::operator()(const polyregion::polyast::TypeSpace::Local &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::TypeSpace::Private>::operator()(const polyregion::polyast::TypeSpace::Private &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::TypeSpace::Constant>::operator()(const polyregion::polyast::TypeSpace::Constant &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::Any>::operator()(const polyregion::polyast::Type::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::Float16>::operator()(const polyregion::polyast::Type::Float16 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::Float32>::operator()(const polyregion::polyast::Type::Float32 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::Float64>::operator()(const polyregion::polyast::Type::Float64 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::IntU8>::operator()(const polyregion::polyast::Type::IntU8 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::IntU16>::operator()(const polyregion::polyast::Type::IntU16 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::IntU32>::operator()(const polyregion::polyast::Type::IntU32 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::IntU64>::operator()(const polyregion::polyast::Type::IntU64 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::IntS8>::operator()(const polyregion::polyast::Type::IntS8 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::IntS16>::operator()(const polyregion::polyast::Type::IntS16 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::IntS32>::operator()(const polyregion::polyast::Type::IntS32 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::IntS64>::operator()(const polyregion::polyast::Type::IntS64 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::Nothing>::operator()(const polyregion::polyast::Type::Nothing &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::Unit0>::operator()(const polyregion::polyast::Type::Unit0 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::Bool1>::operator()(const polyregion::polyast::Type::Bool1 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::Struct>::operator()(const polyregion::polyast::Type::Struct &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::Ptr>::operator()(const polyregion::polyast::Type::Ptr &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::Arr>::operator()(const polyregion::polyast::Type::Arr &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::Var>::operator()(const polyregion::polyast::Type::Var &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::Exec>::operator()(const polyregion::polyast::Type::Exec &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Type::FnRef>::operator()(const polyregion::polyast::Type::FnRef &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::PathStep::Any>::operator()(const polyregion::polyast::PathStep::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::PathStep::Field>::operator()(const polyregion::polyast::PathStep::Field &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::PathStep::Deref>::operator()(const polyregion::polyast::PathStep::Deref &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::PathStep::Index>::operator()(const polyregion::polyast::PathStep::Index &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::PathStep::IndexDyn>::operator()(const polyregion::polyast::PathStep::IndexDyn &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Region::Any>::operator()(const polyregion::polyast::Region::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Region::Rooted>::operator()(const polyregion::polyast::Region::Rooted &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Region::Opaque>::operator()(const polyregion::polyast::Region::Opaque &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::Any>::operator()(const polyregion::polyast::Term::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Term::Float16Const>::operator()(const polyregion::polyast::Term::Float16Const &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Term::Float32Const>::operator()(const polyregion::polyast::Term::Float32Const &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Term::Float64Const>::operator()(const polyregion::polyast::Term::Float64Const &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::IntU8Const>::operator()(const polyregion::polyast::Term::IntU8Const &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::IntU16Const>::operator()(const polyregion::polyast::Term::IntU16Const &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::IntU32Const>::operator()(const polyregion::polyast::Term::IntU32Const &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::IntU64Const>::operator()(const polyregion::polyast::Term::IntU64Const &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::IntS8Const>::operator()(const polyregion::polyast::Term::IntS8Const &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::IntS16Const>::operator()(const polyregion::polyast::Term::IntS16Const &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::IntS32Const>::operator()(const polyregion::polyast::Term::IntS32Const &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::IntS64Const>::operator()(const polyregion::polyast::Term::IntS64Const &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::Unit0Const>::operator()(const polyregion::polyast::Term::Unit0Const &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::Bool1Const>::operator()(const polyregion::polyast::Term::Bool1Const &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Term::NullPtrConst>::operator()(const polyregion::polyast::Term::NullPtrConst &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::StringConst>::operator()(const polyregion::polyast::Term::StringConst &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::Poison>::operator()(const polyregion::polyast::Term::Poison &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::Defer>::operator()(const polyregion::polyast::Term::Defer &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Term::Select>::operator()(const polyregion::polyast::Term::Select &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::Any>::operator()(const polyregion::polyast::Expr::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::Alias>::operator()(const polyregion::polyast::Expr::Alias &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::SpecOp>::operator()(const polyregion::polyast::Expr::SpecOp &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::MathOp>::operator()(const polyregion::polyast::Expr::MathOp &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::IntrOp>::operator()(const polyregion::polyast::Expr::IntrOp &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::Cast>::operator()(const polyregion::polyast::Expr::Cast &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::BitCast>::operator()(const polyregion::polyast::Expr::BitCast &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::Index>::operator()(const polyregion::polyast::Expr::Index &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::RefTo>::operator()(const polyregion::polyast::Expr::RefTo &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::Alloc>::operator()(const polyregion::polyast::Expr::Alloc &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::Invoke>::operator()(const polyregion::polyast::Expr::Invoke &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::ForeignCall>::operator()(const polyregion::polyast::Expr::ForeignCall &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::OffsetOf>::operator()(const polyregion::polyast::Expr::OffsetOf &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Expr::SizeOf>::operator()(const polyregion::polyast::Expr::SizeOf &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Overload>::operator()(const polyregion::polyast::Overload &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::AtomicOp::Any>::operator()(const polyregion::polyast::AtomicOp::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::AtomicOp::Xchg>::operator()(const polyregion::polyast::AtomicOp::Xchg &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::AtomicOp::Add>::operator()(const polyregion::polyast::AtomicOp::Add &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::AtomicOp::Sub>::operator()(const polyregion::polyast::AtomicOp::Sub &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::AtomicOp::And>::operator()(const polyregion::polyast::AtomicOp::And &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::AtomicOp::Or>::operator()(const polyregion::polyast::AtomicOp::Or &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::AtomicOp::Xor>::operator()(const polyregion::polyast::AtomicOp::Xor &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::AtomicOp::Min>::operator()(const polyregion::polyast::AtomicOp::Min &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::AtomicOp::Max>::operator()(const polyregion::polyast::AtomicOp::Max &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::MemScope::Any>::operator()(const polyregion::polyast::MemScope::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::MemScope::Subgroup>::operator()(const polyregion::polyast::MemScope::Subgroup &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::MemScope::Workgroup>::operator()(const polyregion::polyast::MemScope::Workgroup &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::MemScope::Device>::operator()(const polyregion::polyast::MemScope::Device &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::MemScope::System>::operator()(const polyregion::polyast::MemScope::System &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::MemOrder::Any>::operator()(const polyregion::polyast::MemOrder::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::MemOrder::Relaxed>::operator()(const polyregion::polyast::MemOrder::Relaxed &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::MemOrder::Acquire>::operator()(const polyregion::polyast::MemOrder::Acquire &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::MemOrder::Release>::operator()(const polyregion::polyast::MemOrder::Release &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::MemOrder::AcqRel>::operator()(const polyregion::polyast::MemOrder::AcqRel &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::MemOrder::SeqCst>::operator()(const polyregion::polyast::MemOrder::SeqCst &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Direction::Any>::operator()(const polyregion::polyast::Direction::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Direction::LocalToRemote>::operator()(
    const polyregion::polyast::Direction::LocalToRemote &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Direction::RemoteToLocal>::operator()(
    const polyregion::polyast::Direction::RemoteToLocal &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Direction::RemoteToRemote>::operator()(
    const polyregion::polyast::Direction::RemoteToRemote &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::Any>::operator()(const polyregion::polyast::Spec::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::Assert>::operator()(const polyregion::polyast::Spec::Assert &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuBarrierGlobal>::operator()(const polyregion::polyast::Spec::GpuBarrierGlobal &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuBarrierLocal>::operator()(const polyregion::polyast::Spec::GpuBarrierLocal &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuBarrierAll>::operator()(const polyregion::polyast::Spec::GpuBarrierAll &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuFenceGlobal>::operator()(const polyregion::polyast::Spec::GpuFenceGlobal &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuFenceLocal>::operator()(const polyregion::polyast::Spec::GpuFenceLocal &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::GpuFenceAll>::operator()(const polyregion::polyast::Spec::GpuFenceAll &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuGlobalIdx>::operator()(const polyregion::polyast::Spec::GpuGlobalIdx &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuGlobalSize>::operator()(const polyregion::polyast::Spec::GpuGlobalSize &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::GpuGroupIdx>::operator()(const polyregion::polyast::Spec::GpuGroupIdx &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuGroupSize>::operator()(const polyregion::polyast::Spec::GpuGroupSize &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::GpuLocalIdx>::operator()(const polyregion::polyast::Spec::GpuLocalIdx &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuLocalSize>::operator()(const polyregion::polyast::Spec::GpuLocalSize &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::GpuLaneIdx>::operator()(const polyregion::polyast::Spec::GpuLaneIdx &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuSubgroupSize>::operator()(const polyregion::polyast::Spec::GpuSubgroupSize &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuShuffleDown>::operator()(const polyregion::polyast::Spec::GpuShuffleDown &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuShuffleUp>::operator()(const polyregion::polyast::Spec::GpuShuffleUp &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuShuffleIdx>::operator()(const polyregion::polyast::Spec::GpuShuffleIdx &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuShuffleXor>::operator()(const polyregion::polyast::Spec::GpuShuffleXor &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::GpuSubgroupBarrier>::operator()(
    const polyregion::polyast::Spec::GpuSubgroupBarrier &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::GpuBallot>::operator()(const polyregion::polyast::Spec::GpuBallot &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::GpuVoteAny>::operator()(const polyregion::polyast::Spec::GpuVoteAny &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::GpuVoteAll>::operator()(const polyregion::polyast::Spec::GpuVoteAll &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuAtomicRMW>::operator()(const polyregion::polyast::Spec::GpuAtomicRMW &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuAtomicCAS>::operator()(const polyregion::polyast::Spec::GpuAtomicCAS &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuGroupReduce>::operator()(const polyregion::polyast::Spec::GpuGroupReduce &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::GpuGroupInclusiveScan>::operator()(
    const polyregion::polyast::Spec::GpuGroupInclusiveScan &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::GpuGroupExclusiveScan>::operator()(
    const polyregion::polyast::Spec::GpuGroupExclusiveScan &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuVolatileLoad>::operator()(const polyregion::polyast::Spec::GpuVolatileLoad &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::GpuVolatileStore>::operator()(const polyregion::polyast::Spec::GpuVolatileStore &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::RemoteLaunch>::operator()(const polyregion::polyast::Spec::RemoteLaunch &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::RemoteAlloc>::operator()(const polyregion::polyast::Spec::RemoteAlloc &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::RemoteTempAlloc>::operator()(const polyregion::polyast::Spec::RemoteTempAlloc &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::RemoteFree>::operator()(const polyregion::polyast::Spec::RemoteFree &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::RemoteMemcpy>::operator()(const polyregion::polyast::Spec::RemoteMemcpy &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Spec::RemoteSync>::operator()(const polyregion::polyast::Spec::RemoteSync &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::Spec::RemoteExtent>::operator()(const polyregion::polyast::Spec::RemoteExtent &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::Any>::operator()(const polyregion::polyast::Intr::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::BNot>::operator()(const polyregion::polyast::Intr::BNot &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::LogicNot>::operator()(const polyregion::polyast::Intr::LogicNot &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::Pos>::operator()(const polyregion::polyast::Intr::Pos &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::Neg>::operator()(const polyregion::polyast::Intr::Neg &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::Add>::operator()(const polyregion::polyast::Intr::Add &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::Sub>::operator()(const polyregion::polyast::Intr::Sub &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::Mul>::operator()(const polyregion::polyast::Intr::Mul &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::Div>::operator()(const polyregion::polyast::Intr::Div &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::Rem>::operator()(const polyregion::polyast::Intr::Rem &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::Min>::operator()(const polyregion::polyast::Intr::Min &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::Max>::operator()(const polyregion::polyast::Intr::Max &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::BAnd>::operator()(const polyregion::polyast::Intr::BAnd &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::BOr>::operator()(const polyregion::polyast::Intr::BOr &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::BXor>::operator()(const polyregion::polyast::Intr::BXor &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::BSL>::operator()(const polyregion::polyast::Intr::BSL &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::BSR>::operator()(const polyregion::polyast::Intr::BSR &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::BZSR>::operator()(const polyregion::polyast::Intr::BZSR &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::PopCount>::operator()(const polyregion::polyast::Intr::PopCount &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::LogicAnd>::operator()(const polyregion::polyast::Intr::LogicAnd &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::LogicOr>::operator()(const polyregion::polyast::Intr::LogicOr &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::LogicEq>::operator()(const polyregion::polyast::Intr::LogicEq &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::LogicNeq>::operator()(const polyregion::polyast::Intr::LogicNeq &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::LogicLte>::operator()(const polyregion::polyast::Intr::LogicLte &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::LogicGte>::operator()(const polyregion::polyast::Intr::LogicGte &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::LogicLt>::operator()(const polyregion::polyast::Intr::LogicLt &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Intr::LogicGt>::operator()(const polyregion::polyast::Intr::LogicGt &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Any>::operator()(const polyregion::polyast::Math::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Abs>::operator()(const polyregion::polyast::Math::Abs &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Sin>::operator()(const polyregion::polyast::Math::Sin &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Cos>::operator()(const polyregion::polyast::Math::Cos &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Tan>::operator()(const polyregion::polyast::Math::Tan &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Asin>::operator()(const polyregion::polyast::Math::Asin &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Acos>::operator()(const polyregion::polyast::Math::Acos &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Atan>::operator()(const polyregion::polyast::Math::Atan &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Sinh>::operator()(const polyregion::polyast::Math::Sinh &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Cosh>::operator()(const polyregion::polyast::Math::Cosh &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Tanh>::operator()(const polyregion::polyast::Math::Tanh &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Signum>::operator()(const polyregion::polyast::Math::Signum &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Round>::operator()(const polyregion::polyast::Math::Round &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Ceil>::operator()(const polyregion::polyast::Math::Ceil &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Floor>::operator()(const polyregion::polyast::Math::Floor &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Rint>::operator()(const polyregion::polyast::Math::Rint &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Sqrt>::operator()(const polyregion::polyast::Math::Sqrt &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Cbrt>::operator()(const polyregion::polyast::Math::Cbrt &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Exp>::operator()(const polyregion::polyast::Math::Exp &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Expm1>::operator()(const polyregion::polyast::Math::Expm1 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Log>::operator()(const polyregion::polyast::Math::Log &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Log1p>::operator()(const polyregion::polyast::Math::Log1p &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Log10>::operator()(const polyregion::polyast::Math::Log10 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Pow>::operator()(const polyregion::polyast::Math::Pow &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Atan2>::operator()(const polyregion::polyast::Math::Atan2 &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Hypot>::operator()(const polyregion::polyast::Math::Hypot &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Math::Fma>::operator()(const polyregion::polyast::Math::Fma &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::ExceptionKind>::operator()(const polyregion::polyast::ExceptionKind &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Handler>::operator()(const polyregion::polyast::Handler &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::Any>::operator()(const polyregion::polyast::Stmt::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::Var>::operator()(const polyregion::polyast::Stmt::Var &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::Mut>::operator()(const polyregion::polyast::Stmt::Mut &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::Update>::operator()(const polyregion::polyast::Stmt::Update &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::While>::operator()(const polyregion::polyast::Stmt::While &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::ForRange>::operator()(const polyregion::polyast::Stmt::ForRange &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::Break>::operator()(const polyregion::polyast::Stmt::Break &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::Cont>::operator()(const polyregion::polyast::Stmt::Cont &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::Cond>::operator()(const polyregion::polyast::Stmt::Cond &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::Return>::operator()(const polyregion::polyast::Stmt::Return &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::Annotated>::operator()(const polyregion::polyast::Stmt::Annotated &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::Try>::operator()(const polyregion::polyast::Stmt::Try &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::Raise>::operator()(const polyregion::polyast::Stmt::Raise &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Stmt::Rethrow>::operator()(const polyregion::polyast::Stmt::Rethrow &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Signature>::operator()(const polyregion::polyast::Signature &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::FunctionVisibility::Any>::operator()(const polyregion::polyast::FunctionVisibility::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::FunctionVisibility::Internal>::operator()(
    const polyregion::polyast::FunctionVisibility::Internal &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::FunctionVisibility::Exported>::operator()(
    const polyregion::polyast::FunctionVisibility::Exported &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::FunctionFpMode::Any>::operator()(const polyregion::polyast::FunctionFpMode::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::FunctionFpMode::Relaxed>::operator()(const polyregion::polyast::FunctionFpMode::Relaxed &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::FunctionFpMode::Strict>::operator()(const polyregion::polyast::FunctionFpMode::Strict &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::FunctionAffinity::Any>::operator()(const polyregion::polyast::FunctionAffinity::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::FunctionAffinity::Offload>::operator()(
    const polyregion::polyast::FunctionAffinity::Offload &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::FunctionAffinity::Host>::operator()(const polyregion::polyast::FunctionAffinity::Host &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::ArgAccess::Any>::operator()(const polyregion::polyast::ArgAccess::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::ArgAccess::Read>::operator()(const polyregion::polyast::ArgAccess::Read &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::ArgAccess::Write>::operator()(const polyregion::polyast::ArgAccess::Write &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::ArgAccess::ReadWrite>::operator()(const polyregion::polyast::ArgAccess::ReadWrite &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::ArgSizeExpr::Any>::operator()(const polyregion::polyast::ArgSizeExpr::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::ArgSizeExpr::Param>::operator()(const polyregion::polyast::ArgSizeExpr::Param &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::ArgSizeExpr::Const>::operator()(const polyregion::polyast::ArgSizeExpr::Const &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::ArgSizeExpr::Add>::operator()(const polyregion::polyast::ArgSizeExpr::Add &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::ArgSizeExpr::Mul>::operator()(const polyregion::polyast::ArgSizeExpr::Mul &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::ArgSizeExpr::Min>::operator()(const polyregion::polyast::ArgSizeExpr::Min &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::ArgSizeExpr::Result>::operator()(const polyregion::polyast::ArgSizeExpr::Result &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::ArgExtent::Any>::operator()(const polyregion::polyast::ArgExtent::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::ArgExtent::Elements>::operator()(const polyregion::polyast::ArgExtent::Elements &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::ArgExtent::Bytes>::operator()(const polyregion::polyast::ArgExtent::Bytes &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::ArgBoundary>::operator()(const polyregion::polyast::ArgBoundary &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Arg>::operator()(const polyregion::polyast::Arg &x) const noexcept { return x.hash_code(); }
std::size_t std::hash<polyregion::polyast::FunctionDecl>::operator()(const polyregion::polyast::FunctionDecl &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::CallConvention::Any>::operator()(const polyregion::polyast::CallConvention::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::CallConvention::RegularCall>::operator()(
    const polyregion::polyast::CallConvention::RegularCall &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::CallConvention::OffloadEntry>::operator()(
    const polyregion::polyast::CallConvention::OffloadEntry &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Function>::operator()(const polyregion::polyast::Function &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::UnionTagTest::Any>::operator()(const polyregion::polyast::UnionTagTest::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::UnionTagTest::Eq>::operator()(const polyregion::polyast::UnionTagTest::Eq &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::UnionTagTest::Ne>::operator()(const polyregion::polyast::UnionTagTest::Ne &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::UnionTagTest::Lt>::operator()(const polyregion::polyast::UnionTagTest::Lt &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::UnionTagTest::Ge>::operator()(const polyregion::polyast::UnionTagTest::Ge &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::UnionTag>::operator()(const polyregion::polyast::UnionTag &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::StructDef>::operator()(const polyregion::polyast::StructDef &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Mirror>::operator()(const polyregion::polyast::Mirror &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::PassPhase::Any>::operator()(const polyregion::polyast::PassPhase::Any &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::PassPhase::Initial>::operator()(const polyregion::polyast::PassPhase::Initial &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::PassPhase::PostMono>::operator()(const polyregion::polyast::PassPhase::PostMono &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::MetaEntry>::operator()(const polyregion::polyast::MetaEntry &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Program>::operator()(const polyregion::polyast::Program &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::StructLayoutMember>::operator()(const polyregion::polyast::StructLayoutMember &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::StructLayout>::operator()(const polyregion::polyast::StructLayout &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::CompileEvent>::operator()(const polyregion::polyast::CompileEvent &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::PassArg>::operator()(const polyregion::polyast::PassArg &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::PassSpec>::operator()(const polyregion::polyast::PassSpec &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::PassPipeline>::operator()(const polyregion::polyast::PassPipeline &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::PassRunResult>::operator()(const polyregion::polyast::PassRunResult &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::CompileResult>::operator()(const polyregion::polyast::CompileResult &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Interface>::operator()(const polyregion::polyast::Interface &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::Package>::operator()(const polyregion::polyast::Package &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::ProgramTypeSize>::operator()(const polyregion::polyast::ProgramTypeSize &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::ProgramLinkRequest>::operator()(const polyregion::polyast::ProgramLinkRequest &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::PackageFragment>::operator()(const polyregion::polyast::PackageFragment &x) const noexcept {
  return x.hash_code();
}
std::size_t
std::hash<polyregion::polyast::PackageLinkRequest>::operator()(const polyregion::polyast::PackageLinkRequest &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::CompileModule>::operator()(const polyregion::polyast::CompileModule &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::CompileRoot>::operator()(const polyregion::polyast::CompileRoot &x) const noexcept {
  return x.hash_code();
}
std::size_t std::hash<polyregion::polyast::CompileBundle>::operator()(const polyregion::polyast::CompileBundle &x) const noexcept {
  return x.hash_code();
}
