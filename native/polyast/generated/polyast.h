#ifndef _MSC_VER
  #pragma clang diagnostic push
  #pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include "polyregion/export.h"

namespace polyregion::polyast {

template <typename... Ts> class alternatives {
  template <class T> struct id {
    using type = T;
  };

public:
  template <typename T, typename... Us> static constexpr bool all_unique_impl() {
    if constexpr (sizeof...(Us) == 0) return true;
    else return (!std::is_same_v<T, Us> && ...) && all_unique_impl<Us...>();
  }

  template <size_t N, typename T, typename... Us> static constexpr auto at_impl() {
    if constexpr (N == 0) return id<T>();
    else return at_impl<N - 1, Us...>();
  }

  static constexpr size_t size = sizeof...(Ts);
  template <typename T> static constexpr bool contains = (std::is_same_v<T, Ts> || ...);
  template <typename T> static constexpr bool all = (std::is_same_v<T, Ts> && ...);
  static constexpr bool all_unique = all_unique_impl<Ts...>();
  template <size_t N> using at = typename decltype(at_impl<N, Ts...>())::type;

  template <typename F> static bool applyOr(F &&f) { return (f.template operator()<Ts>() || ...); }
};

template <typename F, typename Ret, typename A, typename... Rest> //
A arg1_(Ret (F::*)(A, Rest...));
template <typename F, typename Ret, typename A, typename... Rest> //
A arg1_(Ret (F::*)(A, Rest...) const);
template <typename F> struct arg1 {
  using type = decltype(arg1_(&F::operator()));
};
template <typename T> using arg1_t = typename arg1<T>::type;

#ifndef _MSC_VER
  #pragma clang diagnostic push
  #pragma ide diagnostic ignored "google-explicit-constructor"
#endif

struct Sym;
struct SourcePosition;
struct Origin;
struct Named;

namespace TypeKind {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace TypeKind
namespace TypeSpace {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace TypeSpace
namespace Type {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;

  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  TypeKind::Any kind() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace Type
namespace PathStep {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace PathStep
namespace Region {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace Region
namespace Term {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;

  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  Type::Any tpe() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace Term
namespace Expr {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;

  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  Type::Any tpe() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace Expr

struct Overload;

namespace AtomicOp {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace AtomicOp
namespace MemScope {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace MemScope
namespace MemOrder {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace MemOrder
namespace Direction {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace Direction
namespace Spec {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;

  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  std::vector<Overload> overloads() const;
  std::vector<Term::Any> terms() const;
  Type::Any tpe() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace Spec
namespace Intr {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;

  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  std::vector<Overload> overloads() const;
  std::vector<Term::Any> terms() const;
  Type::Any tpe() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace Intr
namespace Math {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;

  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  std::vector<Overload> overloads() const;
  std::vector<Term::Any> terms() const;
  Type::Any tpe() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace Math

struct ExceptionKind;
struct Handler;

namespace Stmt {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace Stmt

struct Signature;

namespace FunctionVisibility {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace FunctionVisibility
namespace FunctionFpMode {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace FunctionFpMode
namespace FunctionAffinity {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace FunctionAffinity
namespace ArgAccess {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace ArgAccess
namespace ArgSizeExpr {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace ArgSizeExpr
namespace ArgExtent {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace ArgExtent

struct ArgBoundary;
struct Arg;
struct FunctionDecl;

namespace CallConvention {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace CallConvention

struct Function;

namespace UnionTagTest {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace UnionTagTest

struct UnionTag;
struct StructDef;
struct Mirror;

namespace PassPhase {

struct POLYREGION_EXPORT Base;
class Any {
  std::shared_ptr<Base> _v;

public:
  Any(std::shared_ptr<Base> _v) : _v(std::move(_v)) {}
  Any(const Any &other) : _v(other._v) {}
  Any(Any &&other) noexcept : _v(std::move(other._v)) {}
  Any &operator=(const Any &other) { return *this = Any(other); }
  Any &operator=(Any &&other) noexcept {
    std::swap(_v, other._v);
    return *this;
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Any &rhs) const;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;

  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT bool is() const;
  template <typename T> [[nodiscard]] constexpr POLYREGION_EXPORT std::optional<T> get() const;
  template <typename... F> constexpr POLYREGION_EXPORT auto match_total(F &&...fs) const;

  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const;
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Any modify_all(const std::function<T(const T &)> &f) const;
};

} // namespace PassPhase

struct MetaEntry;
struct Program;
struct StructLayoutMember;
struct StructLayout;
struct CompileEvent;
struct PassArg;
struct PassSpec;
struct PassPipeline;
struct PassRunResult;
struct CompileResult;
struct Interface;
struct Package;
struct ProgramTypeSize;
struct ProgramLinkRequest;
struct PackageFragment;
struct PackageLinkRequest;
struct CompileModule;
struct CompileRoot;
struct CompileBundle;

struct POLYREGION_EXPORT Sym {
  std::vector<std::string> fqn;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT Sym withFqn(const std::vector<std::string> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Sym>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Sym modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Sym>) {
      return f(*this);
    }
    return Sym(fqn);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Sym &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Sym &) const;
  explicit Sym(std::vector<std::string> fqn = {}) noexcept;
};

struct POLYREGION_EXPORT SourcePosition {
  std::string file;
  int32_t line;
  std::optional<int32_t> col;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT SourcePosition withFile(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT SourcePosition withLine(const int32_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT SourcePosition withCol(const std::optional<int32_t> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, SourcePosition>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT SourcePosition modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, SourcePosition>) {
      return f(*this);
    }
    return SourcePosition(file, line, col);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const SourcePosition &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const SourcePosition &) const;
  SourcePosition(std::string file, int32_t line, std::optional<int32_t> col = {}) noexcept;
};

struct POLYREGION_EXPORT Origin {
  std::optional<SourcePosition> pos;
  std::optional<std::string> source;
  std::optional<Sym> inlinedFrom;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT Origin withPos(const std::optional<SourcePosition> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Origin withSource(const std::optional<std::string> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Origin withInlinedFrom(const std::optional<Sym> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Origin>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    if (pos) {
      (*pos).collect_where<T, U>(results_, f);
    }
    if (inlinedFrom) {
      (*inlinedFrom).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Origin modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Origin>) {
      return f(*this);
    }
    std::optional<SourcePosition> pos__;
    if (pos) {
      pos__ = (*pos).modify_all<T>(f);
    }
    std::optional<Sym> inlinedFrom__;
    if (inlinedFrom) {
      inlinedFrom__ = (*inlinedFrom).modify_all<T>(f);
    }
    return Origin(pos__, source, inlinedFrom__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Origin &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Origin &) const;
  Origin(std::optional<SourcePosition> pos = {}, std::optional<std::string> source = {}, std::optional<Sym> inlinedFrom = {}) noexcept;
};

struct POLYREGION_EXPORT Named {
  std::string symbol;
  Type::Any tpe;
  Origin origin;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT Named withSymbol(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Named withTpe(const Type::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Named withOrigin(const Origin &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Named>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    tpe.collect_where<T, U>(results_, f);
    origin.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Named modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Named>) {
      return f(*this);
    }
    return Named(symbol, tpe.modify_all<T>(f), origin.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Named &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Named &) const;
  Named(std::string symbol, Type::Any tpe, Origin origin = {}) noexcept;
};

namespace TypeKind {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const TypeKind::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const TypeKind::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT None : TypeKind::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, None>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT None modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, None>) {
      return f(*this);
    }
    return TypeKind::None();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const TypeKind::None &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const TypeKind::None &) const;
  None();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Ref : TypeKind::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Ref>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Ref modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Ref>) {
      return f(*this);
    }
    return TypeKind::Ref();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const TypeKind::Ref &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const TypeKind::Ref &) const;
  Ref();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Integral : TypeKind::Base {
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Integral>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Integral modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Integral>) {
      return f(*this);
    }
    return TypeKind::Integral();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const TypeKind::Integral &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const TypeKind::Integral &) const;
  Integral();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Fractional : TypeKind::Base {
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Fractional>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Fractional modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Fractional>) {
      return f(*this);
    }
    return TypeKind::Fractional();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const TypeKind::Fractional &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const TypeKind::Fractional &) const;
  Fractional();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace TypeKind
namespace TypeSpace {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const TypeSpace::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const TypeSpace::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Global : TypeSpace::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Global>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Global modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Global>) {
      return f(*this);
    }
    return TypeSpace::Global();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const TypeSpace::Global &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const TypeSpace::Global &) const;
  Global();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Local : TypeSpace::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Local>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Local modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Local>) {
      return f(*this);
    }
    return TypeSpace::Local();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const TypeSpace::Local &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const TypeSpace::Local &) const;
  Local();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Private : TypeSpace::Base {
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Private>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Private modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Private>) {
      return f(*this);
    }
    return TypeSpace::Private();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const TypeSpace::Private &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const TypeSpace::Private &) const;
  Private();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Constant : TypeSpace::Base {
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Constant>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Constant modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Constant>) {
      return f(*this);
    }
    return TypeSpace::Constant();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const TypeSpace::Constant &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const TypeSpace::Constant &) const;
  Constant();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace TypeSpace
namespace Type {

struct POLYREGION_EXPORT Base {
  TypeKind::Any kind;
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const Type::Base &) const = 0;

protected:
  explicit Base(TypeKind::Any kind) noexcept;
};

struct POLYREGION_EXPORT Float16 : Type::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Float16>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Float16 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Float16>) {
      return f(*this);
    }
    return Type::Float16();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::Float16 &) const;
  Float16() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Float32 : Type::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Float32>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Float32 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Float32>) {
      return f(*this);
    }
    return Type::Float32();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::Float32 &) const;
  Float32() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Float64 : Type::Base {
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Float64>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Float64 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Float64>) {
      return f(*this);
    }
    return Type::Float64();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::Float64 &) const;
  Float64() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntU8 : Type::Base {
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU8>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntU8 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU8>) {
      return f(*this);
    }
    return Type::IntU8();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::IntU8 &) const;
  IntU8() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntU16 : Type::Base {
  constexpr static uint32_t variant_id = 4;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU16>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntU16 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU16>) {
      return f(*this);
    }
    return Type::IntU16();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::IntU16 &) const;
  IntU16() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntU32 : Type::Base {
  constexpr static uint32_t variant_id = 5;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU32>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntU32 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU32>) {
      return f(*this);
    }
    return Type::IntU32();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::IntU32 &) const;
  IntU32() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntU64 : Type::Base {
  constexpr static uint32_t variant_id = 6;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU64>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntU64 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU64>) {
      return f(*this);
    }
    return Type::IntU64();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::IntU64 &) const;
  IntU64() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntS8 : Type::Base {
  constexpr static uint32_t variant_id = 7;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS8>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntS8 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS8>) {
      return f(*this);
    }
    return Type::IntS8();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::IntS8 &) const;
  IntS8() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntS16 : Type::Base {
  constexpr static uint32_t variant_id = 8;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS16>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntS16 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS16>) {
      return f(*this);
    }
    return Type::IntS16();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::IntS16 &) const;
  IntS16() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntS32 : Type::Base {
  constexpr static uint32_t variant_id = 9;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS32>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntS32 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS32>) {
      return f(*this);
    }
    return Type::IntS32();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::IntS32 &) const;
  IntS32() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntS64 : Type::Base {
  constexpr static uint32_t variant_id = 10;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS64>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntS64 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS64>) {
      return f(*this);
    }
    return Type::IntS64();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::IntS64 &) const;
  IntS64() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Nothing : Type::Base {
  constexpr static uint32_t variant_id = 11;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Nothing>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Nothing modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Nothing>) {
      return f(*this);
    }
    return Type::Nothing();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::Nothing &) const;
  Nothing() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Unit0 : Type::Base {
  constexpr static uint32_t variant_id = 12;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Unit0>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Unit0 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Unit0>) {
      return f(*this);
    }
    return Type::Unit0();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::Unit0 &) const;
  Unit0() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Bool1 : Type::Base {
  constexpr static uint32_t variant_id = 13;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Bool1>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Bool1 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Bool1>) {
      return f(*this);
    }
    return Type::Bool1();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::Bool1 &) const;
  Bool1() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Struct : Type::Base {
  Sym name;
  std::vector<Type::Any> args;
  constexpr static uint32_t variant_id = 14;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Type::Struct withName(const Sym &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Type::Struct withArgs(const std::vector<Type::Any> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Struct>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    name.collect_where<T, U>(results_, f);
    for (auto it = args.begin(); it != args.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Struct modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Struct>) {
      return f(*this);
    }
    std::vector<Type::Any> args__;
    for (auto it = args.begin(); it != args.end(); ++it) {
      args__.emplace_back((*it).modify_all<T>(f));
    }
    return Type::Struct(name.modify_all<T>(f), args__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::Struct &) const;
  Struct(Sym name, std::vector<Type::Any> args = {}) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Ptr : Type::Base {
  Type::Any comp;
  TypeSpace::Any space;
  constexpr static uint32_t variant_id = 15;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Type::Ptr withComp(const Type::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Type::Ptr withSpace(const TypeSpace::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Ptr>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    comp.collect_where<T, U>(results_, f);
    space.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Ptr modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Ptr>) {
      return f(*this);
    }
    return Type::Ptr(comp.modify_all<T>(f), space.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::Ptr &) const;
  Ptr(Type::Any comp, TypeSpace::Any space) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Arr : Type::Base {
  Type::Any comp;
  int32_t length;
  TypeSpace::Any space;
  constexpr static uint32_t variant_id = 16;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Type::Arr withComp(const Type::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Type::Arr withLength(const int32_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Type::Arr withSpace(const TypeSpace::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Arr>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    comp.collect_where<T, U>(results_, f);
    space.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Arr modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Arr>) {
      return f(*this);
    }
    return Type::Arr(comp.modify_all<T>(f), length, space.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::Arr &) const;
  Arr(Type::Any comp, int32_t length, TypeSpace::Any space) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Var : Type::Base {
  std::string name;
  std::optional<int32_t> exactSizeInBytes;
  constexpr static uint32_t variant_id = 17;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Type::Var withName(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Type::Var withExactSizeInBytes(const std::optional<int32_t> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Var>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Var modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Var>) {
      return f(*this);
    }
    return Type::Var(name, exactSizeInBytes);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::Var &) const;
  Var(std::string name, std::optional<int32_t> exactSizeInBytes = {}) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Exec : Type::Base {
  std::vector<Type::Var> tpeVars;
  std::vector<Type::Any> args;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 18;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Type::Exec withTpeVars(const std::vector<Type::Var> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Type::Exec withArgs(const std::vector<Type::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Type::Exec withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Exec>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    for (auto it = tpeVars.begin(); it != tpeVars.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = args.begin(); it != args.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Exec modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Exec>) {
      return f(*this);
    }
    std::vector<Type::Var> tpeVars__;
    for (auto it = tpeVars.begin(); it != tpeVars.end(); ++it) {
      tpeVars__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<Type::Any> args__;
    for (auto it = args.begin(); it != args.end(); ++it) {
      args__.emplace_back((*it).modify_all<T>(f));
    }
    return Type::Exec(tpeVars__, args__, rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::Exec &) const;
  Exec(std::vector<Type::Var> tpeVars, std::vector<Type::Any> args, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT FnRef : Type::Base {
  Sym name;
  constexpr static uint32_t variant_id = 19;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Type::FnRef withName(const Sym &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, FnRef>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    name.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT FnRef modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, FnRef>) {
      return f(*this);
    }
    return Type::FnRef(name.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Type::FnRef &) const;
  explicit FnRef(Sym name) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace Type
namespace PathStep {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const PathStep::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const PathStep::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Field : PathStep::Base {
  std::string name;
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT PathStep::Field withName(const std::string &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Field>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Field modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Field>) {
      return f(*this);
    }
    return PathStep::Field(name);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const PathStep::Field &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const PathStep::Field &) const;
  explicit Field(std::string name) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Deref : PathStep::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Deref>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Deref modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Deref>) {
      return f(*this);
    }
    return PathStep::Deref();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const PathStep::Deref &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const PathStep::Deref &) const;
  Deref();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Index : PathStep::Base {
  int32_t idx;
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT PathStep::Index withIdx(const int32_t &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Index>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Index modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Index>) {
      return f(*this);
    }
    return PathStep::Index(idx);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const PathStep::Index &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const PathStep::Index &) const;
  explicit Index(int32_t idx) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IndexDyn : PathStep::Base {
  Term::Any idx;
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT PathStep::IndexDyn withIdx(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IndexDyn>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    idx.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IndexDyn modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IndexDyn>) {
      return f(*this);
    }
    return PathStep::IndexDyn(idx.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const PathStep::IndexDyn &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const PathStep::IndexDyn &) const;
  explicit IndexDyn(Term::Any idx) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace PathStep
namespace Region {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const Region::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const Region::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Rooted : Region::Base {
  Named root;
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Region::Rooted withRoot(const Named &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Rooted>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    root.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Rooted modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Rooted>) {
      return f(*this);
    }
    return Region::Rooted(root.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Region::Rooted &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Region::Rooted &) const;
  explicit Rooted(Named root) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Opaque : Region::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Opaque>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Opaque modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Opaque>) {
      return f(*this);
    }
    return Region::Opaque();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Region::Opaque &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Region::Opaque &) const;
  Opaque();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace Region
namespace Term {

struct POLYREGION_EXPORT Base {
  Type::Any tpe;
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const Term::Base &) const = 0;

protected:
  explicit Base(Type::Any tpe) noexcept;
};

struct POLYREGION_EXPORT Float16Const : Term::Base {
  float value;
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::Float16Const withValue(const float &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Float16Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Float16Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Float16Const>) {
      return f(*this);
    }
    return Term::Float16Const(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::Float16Const &) const;
  explicit Float16Const(float value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Float32Const : Term::Base {
  float value;
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::Float32Const withValue(const float &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Float32Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Float32Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Float32Const>) {
      return f(*this);
    }
    return Term::Float32Const(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::Float32Const &) const;
  explicit Float32Const(float value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Float64Const : Term::Base {
  double value;
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::Float64Const withValue(const double &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Float64Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Float64Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Float64Const>) {
      return f(*this);
    }
    return Term::Float64Const(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::Float64Const &) const;
  explicit Float64Const(double value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntU8Const : Term::Base {
  int8_t value;
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::IntU8Const withValue(const int8_t &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU8Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntU8Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU8Const>) {
      return f(*this);
    }
    return Term::IntU8Const(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::IntU8Const &) const;
  explicit IntU8Const(int8_t value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntU16Const : Term::Base {
  uint16_t value;
  constexpr static uint32_t variant_id = 4;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::IntU16Const withValue(const uint16_t &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU16Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntU16Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU16Const>) {
      return f(*this);
    }
    return Term::IntU16Const(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::IntU16Const &) const;
  explicit IntU16Const(uint16_t value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntU32Const : Term::Base {
  int32_t value;
  constexpr static uint32_t variant_id = 5;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::IntU32Const withValue(const int32_t &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU32Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntU32Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU32Const>) {
      return f(*this);
    }
    return Term::IntU32Const(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::IntU32Const &) const;
  explicit IntU32Const(int32_t value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntU64Const : Term::Base {
  int64_t value;
  constexpr static uint32_t variant_id = 6;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::IntU64Const withValue(const int64_t &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU64Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntU64Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntU64Const>) {
      return f(*this);
    }
    return Term::IntU64Const(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::IntU64Const &) const;
  explicit IntU64Const(int64_t value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntS8Const : Term::Base {
  int8_t value;
  constexpr static uint32_t variant_id = 7;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::IntS8Const withValue(const int8_t &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS8Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntS8Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS8Const>) {
      return f(*this);
    }
    return Term::IntS8Const(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::IntS8Const &) const;
  explicit IntS8Const(int8_t value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntS16Const : Term::Base {
  int16_t value;
  constexpr static uint32_t variant_id = 8;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::IntS16Const withValue(const int16_t &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS16Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntS16Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS16Const>) {
      return f(*this);
    }
    return Term::IntS16Const(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::IntS16Const &) const;
  explicit IntS16Const(int16_t value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntS32Const : Term::Base {
  int32_t value;
  constexpr static uint32_t variant_id = 9;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::IntS32Const withValue(const int32_t &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS32Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntS32Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS32Const>) {
      return f(*this);
    }
    return Term::IntS32Const(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::IntS32Const &) const;
  explicit IntS32Const(int32_t value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntS64Const : Term::Base {
  int64_t value;
  constexpr static uint32_t variant_id = 10;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::IntS64Const withValue(const int64_t &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS64Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntS64Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntS64Const>) {
      return f(*this);
    }
    return Term::IntS64Const(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::IntS64Const &) const;
  explicit IntS64Const(int64_t value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Unit0Const : Term::Base {
  constexpr static uint32_t variant_id = 11;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Unit0Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Unit0Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Unit0Const>) {
      return f(*this);
    }
    return Term::Unit0Const();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::Unit0Const &) const;
  Unit0Const() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Bool1Const : Term::Base {
  bool value;
  constexpr static uint32_t variant_id = 12;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::Bool1Const withValue(const bool &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Bool1Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Bool1Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Bool1Const>) {
      return f(*this);
    }
    return Term::Bool1Const(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::Bool1Const &) const;
  explicit Bool1Const(bool value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT NullPtrConst : Term::Base {
  Type::Any comp;
  TypeSpace::Any space;
  Region::Any region;
  constexpr static uint32_t variant_id = 13;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::NullPtrConst withComp(const Type::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Term::NullPtrConst withSpace(const TypeSpace::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Term::NullPtrConst withRegion(const Region::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, NullPtrConst>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    comp.collect_where<T, U>(results_, f);
    space.collect_where<T, U>(results_, f);
    region.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT NullPtrConst modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, NullPtrConst>) {
      return f(*this);
    }
    return Term::NullPtrConst(comp.modify_all<T>(f), space.modify_all<T>(f), region.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::NullPtrConst &) const;
  NullPtrConst(Type::Any comp, TypeSpace::Any space, Region::Any region) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT StringConst : Term::Base {
  std::string value;
  constexpr static uint32_t variant_id = 14;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::StringConst withValue(const std::string &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, StringConst>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT StringConst modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, StringConst>) {
      return f(*this);
    }
    return Term::StringConst(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::StringConst &) const;
  explicit StringConst(std::string value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Poison : Term::Base {
  Type::Any t;
  constexpr static uint32_t variant_id = 15;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::Poison withT(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Poison>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    t.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Poison modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Poison>) {
      return f(*this);
    }
    return Term::Poison(t.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::Poison &) const;
  explicit Poison(Type::Any t) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Defer : Term::Base {
  Type::Any t;
  constexpr static uint32_t variant_id = 16;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::Defer withT(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Defer>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    t.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Defer modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Defer>) {
      return f(*this);
    }
    return Term::Defer(t.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::Defer &) const;
  explicit Defer(Type::Any t) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Select : Term::Base {
  Named root;
  std::vector<PathStep::Any> steps;
  Type::Any tpe;
  constexpr static uint32_t variant_id = 17;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Term::Select withRoot(const Named &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Term::Select withSteps(const std::vector<PathStep::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Term::Select withTpe(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Select>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    root.collect_where<T, U>(results_, f);
    for (auto it = steps.begin(); it != steps.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    tpe.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Select modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Select>) {
      return f(*this);
    }
    std::vector<PathStep::Any> steps__;
    for (auto it = steps.begin(); it != steps.end(); ++it) {
      steps__.emplace_back((*it).modify_all<T>(f));
    }
    return Term::Select(root.modify_all<T>(f), steps__, tpe.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Term::Select &) const;
  Select(Named root, std::vector<PathStep::Any> steps, Type::Any tpe) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace Term
namespace Expr {

struct POLYREGION_EXPORT Base {
  Type::Any tpe;
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const Expr::Base &) const = 0;

protected:
  explicit Base(Type::Any tpe) noexcept;
};

struct POLYREGION_EXPORT Alias : Expr::Base {
  Term::Any ref;
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Expr::Alias withRef(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Alias>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    ref.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Alias modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Alias>) {
      return f(*this);
    }
    return Expr::Alias(ref.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Expr::Alias &) const;
  explicit Alias(Term::Any ref) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT SpecOp : Expr::Base {
  Spec::Any op;
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Expr::SpecOp withOp(const Spec::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, SpecOp>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    op.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT SpecOp modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, SpecOp>) {
      return f(*this);
    }
    return Expr::SpecOp(op.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Expr::SpecOp &) const;
  explicit SpecOp(Spec::Any op) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT MathOp : Expr::Base {
  Math::Any op;
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Expr::MathOp withOp(const Math::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, MathOp>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    op.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT MathOp modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, MathOp>) {
      return f(*this);
    }
    return Expr::MathOp(op.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Expr::MathOp &) const;
  explicit MathOp(Math::Any op) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT IntrOp : Expr::Base {
  Intr::Any op;
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Expr::IntrOp withOp(const Intr::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntrOp>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    op.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT IntrOp modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, IntrOp>) {
      return f(*this);
    }
    return Expr::IntrOp(op.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Expr::IntrOp &) const;
  explicit IntrOp(Intr::Any op) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Cast : Expr::Base {
  Term::Any from;
  Type::Any as;
  constexpr static uint32_t variant_id = 4;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Expr::Cast withFrom(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::Cast withAs(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Cast>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    from.collect_where<T, U>(results_, f);
    as.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Cast modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Cast>) {
      return f(*this);
    }
    return Expr::Cast(from.modify_all<T>(f), as.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Expr::Cast &) const;
  Cast(Term::Any from, Type::Any as) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT BitCast : Expr::Base {
  Term::Any from;
  Type::Any as;
  constexpr static uint32_t variant_id = 5;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Expr::BitCast withFrom(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::BitCast withAs(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BitCast>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    from.collect_where<T, U>(results_, f);
    as.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT BitCast modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BitCast>) {
      return f(*this);
    }
    return Expr::BitCast(from.modify_all<T>(f), as.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Expr::BitCast &) const;
  BitCast(Term::Any from, Type::Any as) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Index : Expr::Base {
  Term::Any lhs;
  Term::Any idx;
  Type::Any comp;
  constexpr static uint32_t variant_id = 6;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Expr::Index withLhs(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::Index withIdx(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::Index withComp(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Index>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    lhs.collect_where<T, U>(results_, f);
    idx.collect_where<T, U>(results_, f);
    comp.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Index modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Index>) {
      return f(*this);
    }
    return Expr::Index(lhs.modify_all<T>(f), idx.modify_all<T>(f), comp.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Expr::Index &) const;
  Index(Term::Any lhs, Term::Any idx, Type::Any comp) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT RefTo : Expr::Base {
  Term::Any lhs;
  std::optional<Term::Any> idx;
  Type::Any comp;
  TypeSpace::Any space;
  Region::Any region;
  constexpr static uint32_t variant_id = 7;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Expr::RefTo withLhs(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::RefTo withIdx(const std::optional<Term::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::RefTo withComp(const Type::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::RefTo withSpace(const TypeSpace::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::RefTo withRegion(const Region::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RefTo>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    lhs.collect_where<T, U>(results_, f);
    if (idx) {
      (*idx).collect_where<T, U>(results_, f);
    }
    comp.collect_where<T, U>(results_, f);
    space.collect_where<T, U>(results_, f);
    region.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT RefTo modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RefTo>) {
      return f(*this);
    }
    std::optional<Term::Any> idx__;
    if (idx) {
      idx__ = (*idx).modify_all<T>(f);
    }
    return Expr::RefTo(lhs.modify_all<T>(f), idx__, comp.modify_all<T>(f), space.modify_all<T>(f), region.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Expr::RefTo &) const;
  RefTo(Term::Any lhs, std::optional<Term::Any> idx, Type::Any comp, TypeSpace::Any space, Region::Any region) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Alloc : Expr::Base {
  Type::Any comp;
  Term::Any size;
  TypeSpace::Any space;
  Region::Any region;
  constexpr static uint32_t variant_id = 8;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Expr::Alloc withComp(const Type::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::Alloc withSize(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::Alloc withSpace(const TypeSpace::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::Alloc withRegion(const Region::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Alloc>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    comp.collect_where<T, U>(results_, f);
    size.collect_where<T, U>(results_, f);
    space.collect_where<T, U>(results_, f);
    region.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Alloc modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Alloc>) {
      return f(*this);
    }
    return Expr::Alloc(comp.modify_all<T>(f), size.modify_all<T>(f), space.modify_all<T>(f), region.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Expr::Alloc &) const;
  Alloc(Type::Any comp, Term::Any size, TypeSpace::Any space, Region::Any region) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Invoke : Expr::Base {
  Type::Any callee;
  std::vector<Type::Any> tpeArgs;
  std::optional<Term::Any> receiver;
  std::vector<Term::Any> args;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 9;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Expr::Invoke withCallee(const Type::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::Invoke withTpeArgs(const std::vector<Type::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::Invoke withReceiver(const std::optional<Term::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::Invoke withArgs(const std::vector<Term::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::Invoke withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Invoke>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    callee.collect_where<T, U>(results_, f);
    for (auto it = tpeArgs.begin(); it != tpeArgs.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    if (receiver) {
      (*receiver).collect_where<T, U>(results_, f);
    }
    for (auto it = args.begin(); it != args.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Invoke modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Invoke>) {
      return f(*this);
    }
    std::vector<Type::Any> tpeArgs__;
    for (auto it = tpeArgs.begin(); it != tpeArgs.end(); ++it) {
      tpeArgs__.emplace_back((*it).modify_all<T>(f));
    }
    std::optional<Term::Any> receiver__;
    if (receiver) {
      receiver__ = (*receiver).modify_all<T>(f);
    }
    std::vector<Term::Any> args__;
    for (auto it = args.begin(); it != args.end(); ++it) {
      args__.emplace_back((*it).modify_all<T>(f));
    }
    return Expr::Invoke(callee.modify_all<T>(f), tpeArgs__, receiver__, args__, rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Expr::Invoke &) const;
  Invoke(Type::Any callee, std::vector<Type::Any> tpeArgs, std::optional<Term::Any> receiver, std::vector<Term::Any> args,
         Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT ForeignCall : Expr::Base {
  std::string name;
  std::vector<Term::Any> args;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 10;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Expr::ForeignCall withName(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::ForeignCall withArgs(const std::vector<Term::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::ForeignCall withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ForeignCall>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    for (auto it = args.begin(); it != args.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT ForeignCall modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ForeignCall>) {
      return f(*this);
    }
    std::vector<Term::Any> args__;
    for (auto it = args.begin(); it != args.end(); ++it) {
      args__.emplace_back((*it).modify_all<T>(f));
    }
    return Expr::ForeignCall(name, args__, rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Expr::ForeignCall &) const;
  ForeignCall(std::string name, std::vector<Term::Any> args, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT OffsetOf : Expr::Base {
  Type::Any structTpe;
  std::string field;
  constexpr static uint32_t variant_id = 11;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Expr::OffsetOf withStructTpe(const Type::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Expr::OffsetOf withField(const std::string &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, OffsetOf>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    structTpe.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT OffsetOf modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, OffsetOf>) {
      return f(*this);
    }
    return Expr::OffsetOf(structTpe.modify_all<T>(f), field);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Expr::OffsetOf &) const;
  OffsetOf(Type::Any structTpe, std::string field) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT SizeOf : Expr::Base {
  Type::Any forTpe;
  constexpr static uint32_t variant_id = 12;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Expr::SizeOf withForTpe(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, SizeOf>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    forTpe.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT SizeOf modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, SizeOf>) {
      return f(*this);
    }
    return Expr::SizeOf(forTpe.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Expr::SizeOf &) const;
  explicit SizeOf(Type::Any forTpe) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace Expr

struct POLYREGION_EXPORT Overload {
  std::vector<Type::Any> args;
  Type::Any rtn;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT Overload withArgs(const std::vector<Type::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Overload withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Overload>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    for (auto it = args.begin(); it != args.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Overload modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Overload>) {
      return f(*this);
    }
    std::vector<Type::Any> args__;
    for (auto it = args.begin(); it != args.end(); ++it) {
      args__.emplace_back((*it).modify_all<T>(f));
    }
    return Overload(args__, rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Overload &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Overload &) const;
  Overload(std::vector<Type::Any> args, Type::Any rtn) noexcept;
};

namespace AtomicOp {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const AtomicOp::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const AtomicOp::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Xchg : AtomicOp::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Xchg>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Xchg modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Xchg>) {
      return f(*this);
    }
    return AtomicOp::Xchg();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const AtomicOp::Xchg &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const AtomicOp::Xchg &) const;
  Xchg();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Add : AtomicOp::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Add>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Add modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Add>) {
      return f(*this);
    }
    return AtomicOp::Add();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const AtomicOp::Add &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const AtomicOp::Add &) const;
  Add();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Sub : AtomicOp::Base {
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Sub>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Sub modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Sub>) {
      return f(*this);
    }
    return AtomicOp::Sub();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const AtomicOp::Sub &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const AtomicOp::Sub &) const;
  Sub();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT And : AtomicOp::Base {
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, And>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT And modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, And>) {
      return f(*this);
    }
    return AtomicOp::And();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const AtomicOp::And &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const AtomicOp::And &) const;
  And();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Or : AtomicOp::Base {
  constexpr static uint32_t variant_id = 4;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Or>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Or modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Or>) {
      return f(*this);
    }
    return AtomicOp::Or();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const AtomicOp::Or &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const AtomicOp::Or &) const;
  Or();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Xor : AtomicOp::Base {
  constexpr static uint32_t variant_id = 5;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Xor>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Xor modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Xor>) {
      return f(*this);
    }
    return AtomicOp::Xor();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const AtomicOp::Xor &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const AtomicOp::Xor &) const;
  Xor();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Min : AtomicOp::Base {
  constexpr static uint32_t variant_id = 6;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Min>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Min modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Min>) {
      return f(*this);
    }
    return AtomicOp::Min();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const AtomicOp::Min &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const AtomicOp::Min &) const;
  Min();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Max : AtomicOp::Base {
  constexpr static uint32_t variant_id = 7;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Max>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Max modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Max>) {
      return f(*this);
    }
    return AtomicOp::Max();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const AtomicOp::Max &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const AtomicOp::Max &) const;
  Max();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace AtomicOp
namespace MemScope {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const MemScope::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const MemScope::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Subgroup : MemScope::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Subgroup>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Subgroup modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Subgroup>) {
      return f(*this);
    }
    return MemScope::Subgroup();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const MemScope::Subgroup &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const MemScope::Subgroup &) const;
  Subgroup();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Workgroup : MemScope::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Workgroup>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Workgroup modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Workgroup>) {
      return f(*this);
    }
    return MemScope::Workgroup();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const MemScope::Workgroup &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const MemScope::Workgroup &) const;
  Workgroup();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Device : MemScope::Base {
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Device>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Device modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Device>) {
      return f(*this);
    }
    return MemScope::Device();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const MemScope::Device &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const MemScope::Device &) const;
  Device();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT System : MemScope::Base {
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, System>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT System modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, System>) {
      return f(*this);
    }
    return MemScope::System();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const MemScope::System &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const MemScope::System &) const;
  System();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace MemScope
namespace MemOrder {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const MemOrder::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const MemOrder::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Relaxed : MemOrder::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Relaxed>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Relaxed modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Relaxed>) {
      return f(*this);
    }
    return MemOrder::Relaxed();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const MemOrder::Relaxed &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const MemOrder::Relaxed &) const;
  Relaxed();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Acquire : MemOrder::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Acquire>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Acquire modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Acquire>) {
      return f(*this);
    }
    return MemOrder::Acquire();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const MemOrder::Acquire &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const MemOrder::Acquire &) const;
  Acquire();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Release : MemOrder::Base {
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Release>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Release modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Release>) {
      return f(*this);
    }
    return MemOrder::Release();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const MemOrder::Release &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const MemOrder::Release &) const;
  Release();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT AcqRel : MemOrder::Base {
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, AcqRel>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT AcqRel modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, AcqRel>) {
      return f(*this);
    }
    return MemOrder::AcqRel();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const MemOrder::AcqRel &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const MemOrder::AcqRel &) const;
  AcqRel();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT SeqCst : MemOrder::Base {
  constexpr static uint32_t variant_id = 4;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, SeqCst>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT SeqCst modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, SeqCst>) {
      return f(*this);
    }
    return MemOrder::SeqCst();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const MemOrder::SeqCst &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const MemOrder::SeqCst &) const;
  SeqCst();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace MemOrder
namespace Direction {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const Direction::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const Direction::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT LocalToRemote : Direction::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LocalToRemote>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT LocalToRemote modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LocalToRemote>) {
      return f(*this);
    }
    return Direction::LocalToRemote();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Direction::LocalToRemote &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Direction::LocalToRemote &) const;
  LocalToRemote();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT RemoteToLocal : Direction::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteToLocal>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT RemoteToLocal modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteToLocal>) {
      return f(*this);
    }
    return Direction::RemoteToLocal();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Direction::RemoteToLocal &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Direction::RemoteToLocal &) const;
  RemoteToLocal();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT RemoteToRemote : Direction::Base {
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteToRemote>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT RemoteToRemote modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteToRemote>) {
      return f(*this);
    }
    return Direction::RemoteToRemote();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Direction::RemoteToRemote &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Direction::RemoteToRemote &) const;
  RemoteToRemote();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace Direction
namespace Spec {

struct POLYREGION_EXPORT Base {
  std::vector<Overload> overloads;
  std::vector<Term::Any> terms;
  Type::Any tpe;
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const Spec::Base &) const = 0;

protected:
  Base(std::vector<Overload> overloads, std::vector<Term::Any> terms, Type::Any tpe) noexcept;
};

struct POLYREGION_EXPORT Assert : Spec::Base {
  Term::Any code;
  Term::Any message;
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::Assert withCode(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::Assert withMessage(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Assert>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    code.collect_where<T, U>(results_, f);
    message.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Assert modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Assert>) {
      return f(*this);
    }
    return Spec::Assert(code.modify_all<T>(f), message.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::Assert &) const;
  Assert(Term::Any code, Term::Any message) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuBarrierGlobal : Spec::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuBarrierGlobal>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuBarrierGlobal modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuBarrierGlobal>) {
      return f(*this);
    }
    return Spec::GpuBarrierGlobal();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuBarrierGlobal &) const;
  GpuBarrierGlobal() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuBarrierLocal : Spec::Base {
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuBarrierLocal>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuBarrierLocal modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuBarrierLocal>) {
      return f(*this);
    }
    return Spec::GpuBarrierLocal();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuBarrierLocal &) const;
  GpuBarrierLocal() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuBarrierAll : Spec::Base {
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuBarrierAll>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuBarrierAll modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuBarrierAll>) {
      return f(*this);
    }
    return Spec::GpuBarrierAll();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuBarrierAll &) const;
  GpuBarrierAll() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuFenceGlobal : Spec::Base {
  constexpr static uint32_t variant_id = 4;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuFenceGlobal>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuFenceGlobal modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuFenceGlobal>) {
      return f(*this);
    }
    return Spec::GpuFenceGlobal();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuFenceGlobal &) const;
  GpuFenceGlobal() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuFenceLocal : Spec::Base {
  constexpr static uint32_t variant_id = 5;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuFenceLocal>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuFenceLocal modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuFenceLocal>) {
      return f(*this);
    }
    return Spec::GpuFenceLocal();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuFenceLocal &) const;
  GpuFenceLocal() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuFenceAll : Spec::Base {
  constexpr static uint32_t variant_id = 6;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuFenceAll>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuFenceAll modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuFenceAll>) {
      return f(*this);
    }
    return Spec::GpuFenceAll();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuFenceAll &) const;
  GpuFenceAll() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuGlobalIdx : Spec::Base {
  Term::Any dim;
  constexpr static uint32_t variant_id = 7;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuGlobalIdx withDim(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGlobalIdx>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    dim.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuGlobalIdx modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGlobalIdx>) {
      return f(*this);
    }
    return Spec::GpuGlobalIdx(dim.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuGlobalIdx &) const;
  explicit GpuGlobalIdx(Term::Any dim) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuGlobalSize : Spec::Base {
  Term::Any dim;
  constexpr static uint32_t variant_id = 8;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuGlobalSize withDim(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGlobalSize>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    dim.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuGlobalSize modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGlobalSize>) {
      return f(*this);
    }
    return Spec::GpuGlobalSize(dim.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuGlobalSize &) const;
  explicit GpuGlobalSize(Term::Any dim) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuGroupIdx : Spec::Base {
  Term::Any dim;
  constexpr static uint32_t variant_id = 9;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuGroupIdx withDim(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGroupIdx>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    dim.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuGroupIdx modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGroupIdx>) {
      return f(*this);
    }
    return Spec::GpuGroupIdx(dim.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuGroupIdx &) const;
  explicit GpuGroupIdx(Term::Any dim) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuGroupSize : Spec::Base {
  Term::Any dim;
  constexpr static uint32_t variant_id = 10;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuGroupSize withDim(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGroupSize>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    dim.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuGroupSize modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGroupSize>) {
      return f(*this);
    }
    return Spec::GpuGroupSize(dim.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuGroupSize &) const;
  explicit GpuGroupSize(Term::Any dim) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuLocalIdx : Spec::Base {
  Term::Any dim;
  constexpr static uint32_t variant_id = 11;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuLocalIdx withDim(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuLocalIdx>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    dim.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuLocalIdx modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuLocalIdx>) {
      return f(*this);
    }
    return Spec::GpuLocalIdx(dim.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuLocalIdx &) const;
  explicit GpuLocalIdx(Term::Any dim) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuLocalSize : Spec::Base {
  Term::Any dim;
  constexpr static uint32_t variant_id = 12;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuLocalSize withDim(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuLocalSize>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    dim.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuLocalSize modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuLocalSize>) {
      return f(*this);
    }
    return Spec::GpuLocalSize(dim.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuLocalSize &) const;
  explicit GpuLocalSize(Term::Any dim) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuLaneIdx : Spec::Base {
  constexpr static uint32_t variant_id = 13;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuLaneIdx>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuLaneIdx modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuLaneIdx>) {
      return f(*this);
    }
    return Spec::GpuLaneIdx();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuLaneIdx &) const;
  GpuLaneIdx() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuSubgroupSize : Spec::Base {
  constexpr static uint32_t variant_id = 14;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuSubgroupSize>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuSubgroupSize modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuSubgroupSize>) {
      return f(*this);
    }
    return Spec::GpuSubgroupSize();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuSubgroupSize &) const;
  GpuSubgroupSize() noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuShuffleDown : Spec::Base {
  Term::Any value;
  Term::Any delta;
  Term::Any width;
  Term::Any mask;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 15;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleDown withValue(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleDown withDelta(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleDown withWidth(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleDown withMask(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleDown withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuShuffleDown>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    value.collect_where<T, U>(results_, f);
    delta.collect_where<T, U>(results_, f);
    width.collect_where<T, U>(results_, f);
    mask.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuShuffleDown modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuShuffleDown>) {
      return f(*this);
    }
    return Spec::GpuShuffleDown(value.modify_all<T>(f), delta.modify_all<T>(f), width.modify_all<T>(f), mask.modify_all<T>(f),
                                rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuShuffleDown &) const;
  GpuShuffleDown(Term::Any value, Term::Any delta, Term::Any width, Term::Any mask, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuShuffleUp : Spec::Base {
  Term::Any value;
  Term::Any delta;
  Term::Any width;
  Term::Any mask;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 16;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleUp withValue(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleUp withDelta(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleUp withWidth(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleUp withMask(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleUp withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuShuffleUp>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    value.collect_where<T, U>(results_, f);
    delta.collect_where<T, U>(results_, f);
    width.collect_where<T, U>(results_, f);
    mask.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuShuffleUp modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuShuffleUp>) {
      return f(*this);
    }
    return Spec::GpuShuffleUp(value.modify_all<T>(f), delta.modify_all<T>(f), width.modify_all<T>(f), mask.modify_all<T>(f),
                              rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuShuffleUp &) const;
  GpuShuffleUp(Term::Any value, Term::Any delta, Term::Any width, Term::Any mask, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuShuffleIdx : Spec::Base {
  Term::Any value;
  Term::Any srcLane;
  Term::Any width;
  Term::Any mask;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 17;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleIdx withValue(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleIdx withSrcLane(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleIdx withWidth(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleIdx withMask(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleIdx withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuShuffleIdx>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    value.collect_where<T, U>(results_, f);
    srcLane.collect_where<T, U>(results_, f);
    width.collect_where<T, U>(results_, f);
    mask.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuShuffleIdx modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuShuffleIdx>) {
      return f(*this);
    }
    return Spec::GpuShuffleIdx(value.modify_all<T>(f), srcLane.modify_all<T>(f), width.modify_all<T>(f), mask.modify_all<T>(f),
                               rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuShuffleIdx &) const;
  GpuShuffleIdx(Term::Any value, Term::Any srcLane, Term::Any width, Term::Any mask, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuShuffleXor : Spec::Base {
  Term::Any value;
  Term::Any laneMask;
  Term::Any width;
  Term::Any mask;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 18;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleXor withValue(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleXor withLaneMask(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleXor withWidth(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleXor withMask(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuShuffleXor withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuShuffleXor>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    value.collect_where<T, U>(results_, f);
    laneMask.collect_where<T, U>(results_, f);
    width.collect_where<T, U>(results_, f);
    mask.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuShuffleXor modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuShuffleXor>) {
      return f(*this);
    }
    return Spec::GpuShuffleXor(value.modify_all<T>(f), laneMask.modify_all<T>(f), width.modify_all<T>(f), mask.modify_all<T>(f),
                               rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuShuffleXor &) const;
  GpuShuffleXor(Term::Any value, Term::Any laneMask, Term::Any width, Term::Any mask, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuSubgroupBarrier : Spec::Base {
  Term::Any mask;
  constexpr static uint32_t variant_id = 19;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuSubgroupBarrier withMask(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuSubgroupBarrier>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    mask.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuSubgroupBarrier modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuSubgroupBarrier>) {
      return f(*this);
    }
    return Spec::GpuSubgroupBarrier(mask.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuSubgroupBarrier &) const;
  explicit GpuSubgroupBarrier(Term::Any mask) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuBallot : Spec::Base {
  Term::Any mask;
  Term::Any pred;
  constexpr static uint32_t variant_id = 20;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuBallot withMask(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuBallot withPred(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuBallot>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    mask.collect_where<T, U>(results_, f);
    pred.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuBallot modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuBallot>) {
      return f(*this);
    }
    return Spec::GpuBallot(mask.modify_all<T>(f), pred.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuBallot &) const;
  GpuBallot(Term::Any mask, Term::Any pred) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuVoteAny : Spec::Base {
  Term::Any mask;
  Term::Any pred;
  constexpr static uint32_t variant_id = 21;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuVoteAny withMask(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuVoteAny withPred(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuVoteAny>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    mask.collect_where<T, U>(results_, f);
    pred.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuVoteAny modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuVoteAny>) {
      return f(*this);
    }
    return Spec::GpuVoteAny(mask.modify_all<T>(f), pred.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuVoteAny &) const;
  GpuVoteAny(Term::Any mask, Term::Any pred) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuVoteAll : Spec::Base {
  Term::Any mask;
  Term::Any pred;
  constexpr static uint32_t variant_id = 22;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuVoteAll withMask(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuVoteAll withPred(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuVoteAll>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    mask.collect_where<T, U>(results_, f);
    pred.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuVoteAll modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuVoteAll>) {
      return f(*this);
    }
    return Spec::GpuVoteAll(mask.modify_all<T>(f), pred.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuVoteAll &) const;
  GpuVoteAll(Term::Any mask, Term::Any pred) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuAtomicRMW : Spec::Base {
  AtomicOp::Any op;
  Term::Any ptr;
  Term::Any value;
  MemScope::Any scope;
  MemOrder::Any order;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 23;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuAtomicRMW withOp(const AtomicOp::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuAtomicRMW withPtr(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuAtomicRMW withValue(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuAtomicRMW withScope(const MemScope::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuAtomicRMW withOrder(const MemOrder::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuAtomicRMW withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuAtomicRMW>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    op.collect_where<T, U>(results_, f);
    ptr.collect_where<T, U>(results_, f);
    value.collect_where<T, U>(results_, f);
    scope.collect_where<T, U>(results_, f);
    order.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuAtomicRMW modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuAtomicRMW>) {
      return f(*this);
    }
    return Spec::GpuAtomicRMW(op.modify_all<T>(f), ptr.modify_all<T>(f), value.modify_all<T>(f), scope.modify_all<T>(f),
                              order.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuAtomicRMW &) const;
  GpuAtomicRMW(AtomicOp::Any op, Term::Any ptr, Term::Any value, MemScope::Any scope, MemOrder::Any order, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuAtomicCAS : Spec::Base {
  Term::Any ptr;
  Term::Any expected;
  Term::Any desired;
  MemScope::Any scope;
  MemOrder::Any order;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 24;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuAtomicCAS withPtr(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuAtomicCAS withExpected(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuAtomicCAS withDesired(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuAtomicCAS withScope(const MemScope::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuAtomicCAS withOrder(const MemOrder::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuAtomicCAS withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuAtomicCAS>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    ptr.collect_where<T, U>(results_, f);
    expected.collect_where<T, U>(results_, f);
    desired.collect_where<T, U>(results_, f);
    scope.collect_where<T, U>(results_, f);
    order.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuAtomicCAS modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuAtomicCAS>) {
      return f(*this);
    }
    return Spec::GpuAtomicCAS(ptr.modify_all<T>(f), expected.modify_all<T>(f), desired.modify_all<T>(f), scope.modify_all<T>(f),
                              order.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuAtomicCAS &) const;
  GpuAtomicCAS(Term::Any ptr, Term::Any expected, Term::Any desired, MemScope::Any scope, MemOrder::Any order, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuGroupReduce : Spec::Base {
  AtomicOp::Any op;
  Term::Any value;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 25;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuGroupReduce withOp(const AtomicOp::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuGroupReduce withValue(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuGroupReduce withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGroupReduce>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    op.collect_where<T, U>(results_, f);
    value.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuGroupReduce modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGroupReduce>) {
      return f(*this);
    }
    return Spec::GpuGroupReduce(op.modify_all<T>(f), value.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuGroupReduce &) const;
  GpuGroupReduce(AtomicOp::Any op, Term::Any value, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuGroupInclusiveScan : Spec::Base {
  AtomicOp::Any op;
  Term::Any value;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 26;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuGroupInclusiveScan withOp(const AtomicOp::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuGroupInclusiveScan withValue(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuGroupInclusiveScan withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGroupInclusiveScan>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    op.collect_where<T, U>(results_, f);
    value.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuGroupInclusiveScan modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGroupInclusiveScan>) {
      return f(*this);
    }
    return Spec::GpuGroupInclusiveScan(op.modify_all<T>(f), value.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuGroupInclusiveScan &) const;
  GpuGroupInclusiveScan(AtomicOp::Any op, Term::Any value, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuGroupExclusiveScan : Spec::Base {
  AtomicOp::Any op;
  Term::Any value;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 27;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuGroupExclusiveScan withOp(const AtomicOp::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuGroupExclusiveScan withValue(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuGroupExclusiveScan withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGroupExclusiveScan>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    op.collect_where<T, U>(results_, f);
    value.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuGroupExclusiveScan modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuGroupExclusiveScan>) {
      return f(*this);
    }
    return Spec::GpuGroupExclusiveScan(op.modify_all<T>(f), value.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuGroupExclusiveScan &) const;
  GpuGroupExclusiveScan(AtomicOp::Any op, Term::Any value, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuVolatileLoad : Spec::Base {
  Term::Any ptr;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 28;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuVolatileLoad withPtr(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuVolatileLoad withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuVolatileLoad>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    ptr.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuVolatileLoad modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuVolatileLoad>) {
      return f(*this);
    }
    return Spec::GpuVolatileLoad(ptr.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuVolatileLoad &) const;
  GpuVolatileLoad(Term::Any ptr, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT GpuVolatileStore : Spec::Base {
  Term::Any ptr;
  Term::Any value;
  constexpr static uint32_t variant_id = 29;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuVolatileStore withPtr(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::GpuVolatileStore withValue(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuVolatileStore>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    ptr.collect_where<T, U>(results_, f);
    value.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT GpuVolatileStore modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, GpuVolatileStore>) {
      return f(*this);
    }
    return Spec::GpuVolatileStore(ptr.modify_all<T>(f), value.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::GpuVolatileStore &) const;
  GpuVolatileStore(Term::Any ptr, Term::Any value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT RemoteLaunch : Spec::Base {
  Term::Any context;
  Term::Any kernel;
  std::vector<Type::Any> tpeArgs;
  Term::Any gridX;
  Term::Any gridY;
  Term::Any gridZ;
  Term::Any blockX;
  Term::Any blockY;
  Term::Any blockZ;
  Term::Any shmem;
  std::vector<Term::Any> args;
  constexpr static uint32_t variant_id = 30;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteLaunch withContext(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteLaunch withKernel(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteLaunch withTpeArgs(const std::vector<Type::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteLaunch withGridX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteLaunch withGridY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteLaunch withGridZ(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteLaunch withBlockX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteLaunch withBlockY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteLaunch withBlockZ(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteLaunch withShmem(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteLaunch withArgs(const std::vector<Term::Any> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteLaunch>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    context.collect_where<T, U>(results_, f);
    kernel.collect_where<T, U>(results_, f);
    for (auto it = tpeArgs.begin(); it != tpeArgs.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    gridX.collect_where<T, U>(results_, f);
    gridY.collect_where<T, U>(results_, f);
    gridZ.collect_where<T, U>(results_, f);
    blockX.collect_where<T, U>(results_, f);
    blockY.collect_where<T, U>(results_, f);
    blockZ.collect_where<T, U>(results_, f);
    shmem.collect_where<T, U>(results_, f);
    for (auto it = args.begin(); it != args.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT RemoteLaunch modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteLaunch>) {
      return f(*this);
    }
    std::vector<Type::Any> tpeArgs__;
    for (auto it = tpeArgs.begin(); it != tpeArgs.end(); ++it) {
      tpeArgs__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<Term::Any> args__;
    for (auto it = args.begin(); it != args.end(); ++it) {
      args__.emplace_back((*it).modify_all<T>(f));
    }
    return Spec::RemoteLaunch(context.modify_all<T>(f), kernel.modify_all<T>(f), tpeArgs__, gridX.modify_all<T>(f), gridY.modify_all<T>(f),
                              gridZ.modify_all<T>(f), blockX.modify_all<T>(f), blockY.modify_all<T>(f), blockZ.modify_all<T>(f),
                              shmem.modify_all<T>(f), args__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::RemoteLaunch &) const;
  RemoteLaunch(Term::Any context, Term::Any kernel, std::vector<Type::Any> tpeArgs, Term::Any gridX, Term::Any gridY, Term::Any gridZ,
               Term::Any blockX, Term::Any blockY, Term::Any blockZ, Term::Any shmem, std::vector<Term::Any> args = {}) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT RemoteAlloc : Spec::Base {
  Term::Any context;
  Term::Any bytes;
  constexpr static uint32_t variant_id = 31;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteAlloc withContext(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteAlloc withBytes(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteAlloc>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    context.collect_where<T, U>(results_, f);
    bytes.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT RemoteAlloc modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteAlloc>) {
      return f(*this);
    }
    return Spec::RemoteAlloc(context.modify_all<T>(f), bytes.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::RemoteAlloc &) const;
  RemoteAlloc(Term::Any context, Term::Any bytes) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT RemoteTempAlloc : Spec::Base {
  Term::Any context;
  Term::Any bytes;
  constexpr static uint32_t variant_id = 32;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteTempAlloc withContext(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteTempAlloc withBytes(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteTempAlloc>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    context.collect_where<T, U>(results_, f);
    bytes.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT RemoteTempAlloc modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteTempAlloc>) {
      return f(*this);
    }
    return Spec::RemoteTempAlloc(context.modify_all<T>(f), bytes.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::RemoteTempAlloc &) const;
  RemoteTempAlloc(Term::Any context, Term::Any bytes) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT RemoteFree : Spec::Base {
  Term::Any context;
  Term::Any ptr;
  constexpr static uint32_t variant_id = 33;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteFree withContext(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteFree withPtr(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteFree>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    context.collect_where<T, U>(results_, f);
    ptr.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT RemoteFree modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteFree>) {
      return f(*this);
    }
    return Spec::RemoteFree(context.modify_all<T>(f), ptr.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::RemoteFree &) const;
  RemoteFree(Term::Any context, Term::Any ptr) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT RemoteMemcpy : Spec::Base {
  Term::Any context;
  Term::Any dst;
  Term::Any src;
  Term::Any bytes;
  Direction::Any direction;
  constexpr static uint32_t variant_id = 34;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteMemcpy withContext(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteMemcpy withDst(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteMemcpy withSrc(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteMemcpy withBytes(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteMemcpy withDirection(const Direction::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteMemcpy>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    context.collect_where<T, U>(results_, f);
    dst.collect_where<T, U>(results_, f);
    src.collect_where<T, U>(results_, f);
    bytes.collect_where<T, U>(results_, f);
    direction.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT RemoteMemcpy modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteMemcpy>) {
      return f(*this);
    }
    return Spec::RemoteMemcpy(context.modify_all<T>(f), dst.modify_all<T>(f), src.modify_all<T>(f), bytes.modify_all<T>(f),
                              direction.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::RemoteMemcpy &) const;
  RemoteMemcpy(Term::Any context, Term::Any dst, Term::Any src, Term::Any bytes, Direction::Any direction) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT RemoteSync : Spec::Base {
  Term::Any context;
  constexpr static uint32_t variant_id = 35;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteSync withContext(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteSync>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    context.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT RemoteSync modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteSync>) {
      return f(*this);
    }
    return Spec::RemoteSync(context.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::RemoteSync &) const;
  explicit RemoteSync(Term::Any context) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT RemoteExtent : Spec::Base {
  Term::Any context;
  Term::Any ptr;
  Term::Any bytes;
  constexpr static uint32_t variant_id = 36;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteExtent withContext(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteExtent withPtr(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Spec::RemoteExtent withBytes(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteExtent>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    context.collect_where<T, U>(results_, f);
    ptr.collect_where<T, U>(results_, f);
    bytes.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT RemoteExtent modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RemoteExtent>) {
      return f(*this);
    }
    return Spec::RemoteExtent(context.modify_all<T>(f), ptr.modify_all<T>(f), bytes.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Spec::RemoteExtent &) const;
  RemoteExtent(Term::Any context, Term::Any ptr, Term::Any bytes) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace Spec
namespace Intr {

struct POLYREGION_EXPORT Base {
  std::vector<Overload> overloads;
  std::vector<Term::Any> terms;
  Type::Any tpe;
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const Intr::Base &) const = 0;

protected:
  Base(std::vector<Overload> overloads, std::vector<Term::Any> terms, Type::Any tpe) noexcept;
};

struct POLYREGION_EXPORT BNot : Intr::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::BNot withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::BNot withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BNot>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT BNot modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BNot>) {
      return f(*this);
    }
    return Intr::BNot(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::BNot &) const;
  BNot(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT LogicNot : Intr::Base {
  Term::Any x;
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicNot withX(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicNot>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT LogicNot modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicNot>) {
      return f(*this);
    }
    return Intr::LogicNot(x.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::LogicNot &) const;
  explicit LogicNot(Term::Any x) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Pos : Intr::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::Pos withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Pos withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Pos>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Pos modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Pos>) {
      return f(*this);
    }
    return Intr::Pos(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::Pos &) const;
  Pos(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Neg : Intr::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::Neg withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Neg withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Neg>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Neg modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Neg>) {
      return f(*this);
    }
    return Intr::Neg(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::Neg &) const;
  Neg(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Add : Intr::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 4;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::Add withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Add withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Add withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Add>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Add modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Add>) {
      return f(*this);
    }
    return Intr::Add(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::Add &) const;
  Add(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Sub : Intr::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 5;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::Sub withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Sub withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Sub withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Sub>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Sub modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Sub>) {
      return f(*this);
    }
    return Intr::Sub(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::Sub &) const;
  Sub(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Mul : Intr::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 6;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::Mul withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Mul withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Mul withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Mul>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Mul modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Mul>) {
      return f(*this);
    }
    return Intr::Mul(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::Mul &) const;
  Mul(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Div : Intr::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 7;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::Div withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Div withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Div withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Div>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Div modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Div>) {
      return f(*this);
    }
    return Intr::Div(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::Div &) const;
  Div(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Rem : Intr::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 8;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::Rem withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Rem withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Rem withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Rem>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Rem modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Rem>) {
      return f(*this);
    }
    return Intr::Rem(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::Rem &) const;
  Rem(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Min : Intr::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 9;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::Min withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Min withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Min withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Min>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Min modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Min>) {
      return f(*this);
    }
    return Intr::Min(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::Min &) const;
  Min(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Max : Intr::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 10;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::Max withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Max withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::Max withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Max>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Max modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Max>) {
      return f(*this);
    }
    return Intr::Max(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::Max &) const;
  Max(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT BAnd : Intr::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 11;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::BAnd withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::BAnd withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::BAnd withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BAnd>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT BAnd modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BAnd>) {
      return f(*this);
    }
    return Intr::BAnd(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::BAnd &) const;
  BAnd(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT BOr : Intr::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 12;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::BOr withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::BOr withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::BOr withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BOr>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT BOr modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BOr>) {
      return f(*this);
    }
    return Intr::BOr(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::BOr &) const;
  BOr(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT BXor : Intr::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 13;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::BXor withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::BXor withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::BXor withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BXor>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT BXor modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BXor>) {
      return f(*this);
    }
    return Intr::BXor(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::BXor &) const;
  BXor(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT BSL : Intr::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 14;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::BSL withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::BSL withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::BSL withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BSL>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT BSL modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BSL>) {
      return f(*this);
    }
    return Intr::BSL(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::BSL &) const;
  BSL(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT BSR : Intr::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 15;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::BSR withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::BSR withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::BSR withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BSR>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT BSR modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BSR>) {
      return f(*this);
    }
    return Intr::BSR(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::BSR &) const;
  BSR(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT BZSR : Intr::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 16;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::BZSR withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::BZSR withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::BZSR withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BZSR>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT BZSR modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, BZSR>) {
      return f(*this);
    }
    return Intr::BZSR(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::BZSR &) const;
  BZSR(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT PopCount : Intr::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 17;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::PopCount withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::PopCount withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PopCount>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT PopCount modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PopCount>) {
      return f(*this);
    }
    return Intr::PopCount(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::PopCount &) const;
  PopCount(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT LogicAnd : Intr::Base {
  Term::Any x;
  Term::Any y;
  constexpr static uint32_t variant_id = 18;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicAnd withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicAnd withY(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicAnd>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT LogicAnd modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicAnd>) {
      return f(*this);
    }
    return Intr::LogicAnd(x.modify_all<T>(f), y.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::LogicAnd &) const;
  LogicAnd(Term::Any x, Term::Any y) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT LogicOr : Intr::Base {
  Term::Any x;
  Term::Any y;
  constexpr static uint32_t variant_id = 19;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicOr withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicOr withY(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicOr>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT LogicOr modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicOr>) {
      return f(*this);
    }
    return Intr::LogicOr(x.modify_all<T>(f), y.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::LogicOr &) const;
  LogicOr(Term::Any x, Term::Any y) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT LogicEq : Intr::Base {
  Term::Any x;
  Term::Any y;
  constexpr static uint32_t variant_id = 20;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicEq withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicEq withY(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicEq>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT LogicEq modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicEq>) {
      return f(*this);
    }
    return Intr::LogicEq(x.modify_all<T>(f), y.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::LogicEq &) const;
  LogicEq(Term::Any x, Term::Any y) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT LogicNeq : Intr::Base {
  Term::Any x;
  Term::Any y;
  constexpr static uint32_t variant_id = 21;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicNeq withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicNeq withY(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicNeq>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT LogicNeq modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicNeq>) {
      return f(*this);
    }
    return Intr::LogicNeq(x.modify_all<T>(f), y.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::LogicNeq &) const;
  LogicNeq(Term::Any x, Term::Any y) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT LogicLte : Intr::Base {
  Term::Any x;
  Term::Any y;
  constexpr static uint32_t variant_id = 22;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicLte withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicLte withY(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicLte>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT LogicLte modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicLte>) {
      return f(*this);
    }
    return Intr::LogicLte(x.modify_all<T>(f), y.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::LogicLte &) const;
  LogicLte(Term::Any x, Term::Any y) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT LogicGte : Intr::Base {
  Term::Any x;
  Term::Any y;
  constexpr static uint32_t variant_id = 23;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicGte withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicGte withY(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicGte>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT LogicGte modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicGte>) {
      return f(*this);
    }
    return Intr::LogicGte(x.modify_all<T>(f), y.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::LogicGte &) const;
  LogicGte(Term::Any x, Term::Any y) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT LogicLt : Intr::Base {
  Term::Any x;
  Term::Any y;
  constexpr static uint32_t variant_id = 24;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicLt withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicLt withY(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicLt>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT LogicLt modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicLt>) {
      return f(*this);
    }
    return Intr::LogicLt(x.modify_all<T>(f), y.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::LogicLt &) const;
  LogicLt(Term::Any x, Term::Any y) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT LogicGt : Intr::Base {
  Term::Any x;
  Term::Any y;
  constexpr static uint32_t variant_id = 25;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicGt withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Intr::LogicGt withY(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicGt>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT LogicGt modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, LogicGt>) {
      return f(*this);
    }
    return Intr::LogicGt(x.modify_all<T>(f), y.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Intr::LogicGt &) const;
  LogicGt(Term::Any x, Term::Any y) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace Intr
namespace Math {

struct POLYREGION_EXPORT Base {
  std::vector<Overload> overloads;
  std::vector<Term::Any> terms;
  Type::Any tpe;
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const Math::Base &) const = 0;

protected:
  Base(std::vector<Overload> overloads, std::vector<Term::Any> terms, Type::Any tpe) noexcept;
};

struct POLYREGION_EXPORT Abs : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Abs withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Abs withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Abs>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Abs modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Abs>) {
      return f(*this);
    }
    return Math::Abs(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Abs &) const;
  Abs(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Sin : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Sin withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Sin withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Sin>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Sin modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Sin>) {
      return f(*this);
    }
    return Math::Sin(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Sin &) const;
  Sin(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Cos : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Cos withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Cos withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Cos>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Cos modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Cos>) {
      return f(*this);
    }
    return Math::Cos(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Cos &) const;
  Cos(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Tan : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Tan withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Tan withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Tan>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Tan modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Tan>) {
      return f(*this);
    }
    return Math::Tan(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Tan &) const;
  Tan(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Asin : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 4;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Asin withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Asin withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Asin>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Asin modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Asin>) {
      return f(*this);
    }
    return Math::Asin(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Asin &) const;
  Asin(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Acos : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 5;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Acos withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Acos withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Acos>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Acos modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Acos>) {
      return f(*this);
    }
    return Math::Acos(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Acos &) const;
  Acos(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Atan : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 6;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Atan withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Atan withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Atan>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Atan modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Atan>) {
      return f(*this);
    }
    return Math::Atan(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Atan &) const;
  Atan(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Sinh : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 7;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Sinh withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Sinh withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Sinh>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Sinh modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Sinh>) {
      return f(*this);
    }
    return Math::Sinh(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Sinh &) const;
  Sinh(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Cosh : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 8;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Cosh withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Cosh withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Cosh>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Cosh modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Cosh>) {
      return f(*this);
    }
    return Math::Cosh(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Cosh &) const;
  Cosh(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Tanh : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 9;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Tanh withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Tanh withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Tanh>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Tanh modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Tanh>) {
      return f(*this);
    }
    return Math::Tanh(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Tanh &) const;
  Tanh(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Signum : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 10;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Signum withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Signum withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Signum>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Signum modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Signum>) {
      return f(*this);
    }
    return Math::Signum(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Signum &) const;
  Signum(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Round : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 11;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Round withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Round withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Round>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Round modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Round>) {
      return f(*this);
    }
    return Math::Round(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Round &) const;
  Round(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Ceil : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 12;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Ceil withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Ceil withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Ceil>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Ceil modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Ceil>) {
      return f(*this);
    }
    return Math::Ceil(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Ceil &) const;
  Ceil(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Floor : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 13;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Floor withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Floor withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Floor>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Floor modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Floor>) {
      return f(*this);
    }
    return Math::Floor(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Floor &) const;
  Floor(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Rint : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 14;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Rint withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Rint withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Rint>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Rint modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Rint>) {
      return f(*this);
    }
    return Math::Rint(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Rint &) const;
  Rint(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Sqrt : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 15;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Sqrt withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Sqrt withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Sqrt>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Sqrt modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Sqrt>) {
      return f(*this);
    }
    return Math::Sqrt(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Sqrt &) const;
  Sqrt(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Cbrt : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 16;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Cbrt withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Cbrt withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Cbrt>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Cbrt modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Cbrt>) {
      return f(*this);
    }
    return Math::Cbrt(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Cbrt &) const;
  Cbrt(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Exp : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 17;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Exp withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Exp withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Exp>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Exp modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Exp>) {
      return f(*this);
    }
    return Math::Exp(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Exp &) const;
  Exp(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Expm1 : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 18;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Expm1 withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Expm1 withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Expm1>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Expm1 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Expm1>) {
      return f(*this);
    }
    return Math::Expm1(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Expm1 &) const;
  Expm1(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Log : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 19;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Log withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Log withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Log>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Log modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Log>) {
      return f(*this);
    }
    return Math::Log(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Log &) const;
  Log(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Log1p : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 20;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Log1p withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Log1p withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Log1p>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Log1p modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Log1p>) {
      return f(*this);
    }
    return Math::Log1p(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Log1p &) const;
  Log1p(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Log10 : Math::Base {
  Term::Any x;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 21;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Log10 withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Log10 withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Log10>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Log10 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Log10>) {
      return f(*this);
    }
    return Math::Log10(x.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Log10 &) const;
  Log10(Term::Any x, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Pow : Math::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 22;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Pow withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Pow withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Pow withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Pow>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Pow modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Pow>) {
      return f(*this);
    }
    return Math::Pow(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Pow &) const;
  Pow(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Atan2 : Math::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 23;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Atan2 withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Atan2 withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Atan2 withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Atan2>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Atan2 modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Atan2>) {
      return f(*this);
    }
    return Math::Atan2(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Atan2 &) const;
  Atan2(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Hypot : Math::Base {
  Term::Any x;
  Term::Any y;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 24;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Hypot withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Hypot withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Hypot withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Hypot>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Hypot modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Hypot>) {
      return f(*this);
    }
    return Math::Hypot(x.modify_all<T>(f), y.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Hypot &) const;
  Hypot(Term::Any x, Term::Any y, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Fma : Math::Base {
  Term::Any x;
  Term::Any y;
  Term::Any z;
  Type::Any rtn;
  constexpr static uint32_t variant_id = 25;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Math::Fma withX(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Fma withY(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Fma withZ(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Math::Fma withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Fma>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    x.collect_where<T, U>(results_, f);
    y.collect_where<T, U>(results_, f);
    z.collect_where<T, U>(results_, f);
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Fma modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Fma>) {
      return f(*this);
    }
    return Math::Fma(x.modify_all<T>(f), y.modify_all<T>(f), z.modify_all<T>(f), rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Math::Fma &) const;
  Fma(Term::Any x, Term::Any y, Term::Any z, Type::Any rtn) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace Math

struct POLYREGION_EXPORT ExceptionKind {
  Type::Any tpe;
  std::string sourceName;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT ExceptionKind withTpe(const Type::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT ExceptionKind withSourceName(const std::string &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ExceptionKind>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    tpe.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT ExceptionKind modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ExceptionKind>) {
      return f(*this);
    }
    return ExceptionKind(tpe.modify_all<T>(f), sourceName);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const ExceptionKind &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ExceptionKind &) const;
  ExceptionKind(Type::Any tpe, std::string sourceName) noexcept;
};

struct POLYREGION_EXPORT Handler {
  std::optional<ExceptionKind> caught;
  std::optional<Named> binder;
  std::vector<Stmt::Any> body;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT Handler withCaught(const std::optional<ExceptionKind> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Handler withBinder(const std::optional<Named> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Handler withBody(const std::vector<Stmt::Any> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Handler>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    if (caught) {
      (*caught).collect_where<T, U>(results_, f);
    }
    if (binder) {
      (*binder).collect_where<T, U>(results_, f);
    }
    for (auto it = body.begin(); it != body.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Handler modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Handler>) {
      return f(*this);
    }
    std::optional<ExceptionKind> caught__;
    if (caught) {
      caught__ = (*caught).modify_all<T>(f);
    }
    std::optional<Named> binder__;
    if (binder) {
      binder__ = (*binder).modify_all<T>(f);
    }
    std::vector<Stmt::Any> body__;
    for (auto it = body.begin(); it != body.end(); ++it) {
      body__.emplace_back((*it).modify_all<T>(f));
    }
    return Handler(caught__, binder__, body__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Handler &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Handler &) const;
  Handler(std::optional<ExceptionKind> caught = {}, std::optional<Named> binder = {}, std::vector<Stmt::Any> body = {}) noexcept;
};

namespace Stmt {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const Stmt::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const Stmt::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Var : Stmt::Base {
  Named name;
  std::optional<Expr::Any> expr;
  bool isMutable;
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Var withName(const Named &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Var withExpr(const std::optional<Expr::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Var withIsMutable(const bool &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Var>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    name.collect_where<T, U>(results_, f);
    if (expr) {
      (*expr).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Var modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Var>) {
      return f(*this);
    }
    std::optional<Expr::Any> expr__;
    if (expr) {
      expr__ = (*expr).modify_all<T>(f);
    }
    return Stmt::Var(name.modify_all<T>(f), expr__, isMutable);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Stmt::Var &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Stmt::Var &) const;
  Var(Named name, std::optional<Expr::Any> expr, bool isMutable) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Mut : Stmt::Base {
  Term::Select name;
  Expr::Any expr;
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Mut withName(const Term::Select &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Mut withExpr(const Expr::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Mut>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    name.collect_where<T, U>(results_, f);
    expr.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Mut modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Mut>) {
      return f(*this);
    }
    return Stmt::Mut(name.modify_all<T>(f), expr.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Stmt::Mut &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Stmt::Mut &) const;
  Mut(Term::Select name, Expr::Any expr) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Update : Stmt::Base {
  Term::Select lhs;
  Term::Any idx;
  Term::Any value;
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Update withLhs(const Term::Select &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Update withIdx(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Update withValue(const Term::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Update>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    lhs.collect_where<T, U>(results_, f);
    idx.collect_where<T, U>(results_, f);
    value.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Update modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Update>) {
      return f(*this);
    }
    return Stmt::Update(lhs.modify_all<T>(f), idx.modify_all<T>(f), value.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Stmt::Update &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Stmt::Update &) const;
  Update(Term::Select lhs, Term::Any idx, Term::Any value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT While : Stmt::Base {
  Term::Any cond;
  std::vector<Stmt::Any> body;
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Stmt::While withCond(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::While withBody(const std::vector<Stmt::Any> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, While>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    cond.collect_where<T, U>(results_, f);
    for (auto it = body.begin(); it != body.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT While modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, While>) {
      return f(*this);
    }
    std::vector<Stmt::Any> body__;
    for (auto it = body.begin(); it != body.end(); ++it) {
      body__.emplace_back((*it).modify_all<T>(f));
    }
    return Stmt::While(cond.modify_all<T>(f), body__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Stmt::While &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Stmt::While &) const;
  While(Term::Any cond, std::vector<Stmt::Any> body = {}) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT ForRange : Stmt::Base {
  Named induction;
  Term::Any lbIncl;
  Term::Any ubExcl;
  Term::Any step;
  std::vector<Stmt::Any> body;
  constexpr static uint32_t variant_id = 4;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Stmt::ForRange withInduction(const Named &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::ForRange withLbIncl(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::ForRange withUbExcl(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::ForRange withStep(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::ForRange withBody(const std::vector<Stmt::Any> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ForRange>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    induction.collect_where<T, U>(results_, f);
    lbIncl.collect_where<T, U>(results_, f);
    ubExcl.collect_where<T, U>(results_, f);
    step.collect_where<T, U>(results_, f);
    for (auto it = body.begin(); it != body.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT ForRange modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ForRange>) {
      return f(*this);
    }
    std::vector<Stmt::Any> body__;
    for (auto it = body.begin(); it != body.end(); ++it) {
      body__.emplace_back((*it).modify_all<T>(f));
    }
    return Stmt::ForRange(induction.modify_all<T>(f), lbIncl.modify_all<T>(f), ubExcl.modify_all<T>(f), step.modify_all<T>(f), body__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Stmt::ForRange &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Stmt::ForRange &) const;
  ForRange(Named induction, Term::Any lbIncl, Term::Any ubExcl, Term::Any step, std::vector<Stmt::Any> body = {}) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Break : Stmt::Base {
  constexpr static uint32_t variant_id = 5;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Break>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Break modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Break>) {
      return f(*this);
    }
    return Stmt::Break();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Stmt::Break &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Stmt::Break &) const;
  Break();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Cont : Stmt::Base {
  constexpr static uint32_t variant_id = 6;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Cont>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Cont modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Cont>) {
      return f(*this);
    }
    return Stmt::Cont();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Stmt::Cont &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Stmt::Cont &) const;
  Cont();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Cond : Stmt::Base {
  Term::Any cond;
  std::vector<Stmt::Any> trueBr;
  std::vector<Stmt::Any> falseBr;
  constexpr static uint32_t variant_id = 7;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Cond withCond(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Cond withTrueBr(const std::vector<Stmt::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Cond withFalseBr(const std::vector<Stmt::Any> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Cond>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    cond.collect_where<T, U>(results_, f);
    for (auto it = trueBr.begin(); it != trueBr.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = falseBr.begin(); it != falseBr.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Cond modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Cond>) {
      return f(*this);
    }
    std::vector<Stmt::Any> trueBr__;
    for (auto it = trueBr.begin(); it != trueBr.end(); ++it) {
      trueBr__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<Stmt::Any> falseBr__;
    for (auto it = falseBr.begin(); it != falseBr.end(); ++it) {
      falseBr__.emplace_back((*it).modify_all<T>(f));
    }
    return Stmt::Cond(cond.modify_all<T>(f), trueBr__, falseBr__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Stmt::Cond &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Stmt::Cond &) const;
  Cond(Term::Any cond, std::vector<Stmt::Any> trueBr = {}, std::vector<Stmt::Any> falseBr = {}) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Return : Stmt::Base {
  Expr::Any value;
  constexpr static uint32_t variant_id = 8;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Return withValue(const Expr::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Return>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    value.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Return modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Return>) {
      return f(*this);
    }
    return Stmt::Return(value.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Stmt::Return &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Stmt::Return &) const;
  explicit Return(Expr::Any value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Annotated : Stmt::Base {
  Stmt::Any inner;
  std::optional<SourcePosition> pos;
  std::optional<std::string> comment;
  constexpr static uint32_t variant_id = 9;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Annotated withInner(const Stmt::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Annotated withPos(const std::optional<SourcePosition> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Annotated withComment(const std::optional<std::string> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Annotated>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    inner.collect_where<T, U>(results_, f);
    if (pos) {
      (*pos).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Annotated modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Annotated>) {
      return f(*this);
    }
    std::optional<SourcePosition> pos__;
    if (pos) {
      pos__ = (*pos).modify_all<T>(f);
    }
    return Stmt::Annotated(inner.modify_all<T>(f), pos__, comment);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Stmt::Annotated &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Stmt::Annotated &) const;
  Annotated(Stmt::Any inner, std::optional<SourcePosition> pos = {}, std::optional<std::string> comment = {}) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Try : Stmt::Base {
  std::vector<Stmt::Any> body;
  std::vector<Handler> handlers;
  std::vector<Stmt::Any> fin;
  constexpr static uint32_t variant_id = 10;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Try withBody(const std::vector<Stmt::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Try withHandlers(const std::vector<Handler> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Try withFin(const std::vector<Stmt::Any> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Try>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    for (auto it = body.begin(); it != body.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = handlers.begin(); it != handlers.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = fin.begin(); it != fin.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Try modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Try>) {
      return f(*this);
    }
    std::vector<Stmt::Any> body__;
    for (auto it = body.begin(); it != body.end(); ++it) {
      body__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<Handler> handlers__;
    for (auto it = handlers.begin(); it != handlers.end(); ++it) {
      handlers__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<Stmt::Any> fin__;
    for (auto it = fin.begin(); it != fin.end(); ++it) {
      fin__.emplace_back((*it).modify_all<T>(f));
    }
    return Stmt::Try(body__, handlers__, fin__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Stmt::Try &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Stmt::Try &) const;
  Try(std::vector<Stmt::Any> body = {}, std::vector<Handler> handlers = {}, std::vector<Stmt::Any> fin = {}) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Raise : Stmt::Base {
  Term::Any value;
  ExceptionKind exceptionKind;
  std::vector<Stmt::Any> cleanup;
  constexpr static uint32_t variant_id = 11;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Raise withValue(const Term::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Raise withExceptionKind(const ExceptionKind &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Stmt::Raise withCleanup(const std::vector<Stmt::Any> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Raise>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    value.collect_where<T, U>(results_, f);
    exceptionKind.collect_where<T, U>(results_, f);
    for (auto it = cleanup.begin(); it != cleanup.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Raise modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Raise>) {
      return f(*this);
    }
    std::vector<Stmt::Any> cleanup__;
    for (auto it = cleanup.begin(); it != cleanup.end(); ++it) {
      cleanup__.emplace_back((*it).modify_all<T>(f));
    }
    return Stmt::Raise(value.modify_all<T>(f), exceptionKind.modify_all<T>(f), cleanup__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Stmt::Raise &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Stmt::Raise &) const;
  Raise(Term::Any value, ExceptionKind exceptionKind, std::vector<Stmt::Any> cleanup = {}) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Rethrow : Stmt::Base {
  constexpr static uint32_t variant_id = 12;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Rethrow>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Rethrow modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Rethrow>) {
      return f(*this);
    }
    return Stmt::Rethrow();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Stmt::Rethrow &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Stmt::Rethrow &) const;
  Rethrow();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace Stmt

struct POLYREGION_EXPORT Signature {
  Sym name;
  std::vector<Type::Var> tpeVars;
  std::optional<Type::Any> receiver;
  std::vector<Type::Any> args;
  std::vector<Type::Any> moduleCaptures;
  std::vector<Type::Any> termCaptures;
  Type::Any rtn;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT Signature withName(const Sym &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Signature withTpeVars(const std::vector<Type::Var> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Signature withReceiver(const std::optional<Type::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Signature withArgs(const std::vector<Type::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Signature withModuleCaptures(const std::vector<Type::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Signature withTermCaptures(const std::vector<Type::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Signature withRtn(const Type::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Signature>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    name.collect_where<T, U>(results_, f);
    for (auto it = tpeVars.begin(); it != tpeVars.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    if (receiver) {
      (*receiver).collect_where<T, U>(results_, f);
    }
    for (auto it = args.begin(); it != args.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = moduleCaptures.begin(); it != moduleCaptures.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = termCaptures.begin(); it != termCaptures.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    rtn.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Signature modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Signature>) {
      return f(*this);
    }
    std::vector<Type::Var> tpeVars__;
    for (auto it = tpeVars.begin(); it != tpeVars.end(); ++it) {
      tpeVars__.emplace_back((*it).modify_all<T>(f));
    }
    std::optional<Type::Any> receiver__;
    if (receiver) {
      receiver__ = (*receiver).modify_all<T>(f);
    }
    std::vector<Type::Any> args__;
    for (auto it = args.begin(); it != args.end(); ++it) {
      args__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<Type::Any> moduleCaptures__;
    for (auto it = moduleCaptures.begin(); it != moduleCaptures.end(); ++it) {
      moduleCaptures__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<Type::Any> termCaptures__;
    for (auto it = termCaptures.begin(); it != termCaptures.end(); ++it) {
      termCaptures__.emplace_back((*it).modify_all<T>(f));
    }
    return Signature(name.modify_all<T>(f), tpeVars__, receiver__, args__, moduleCaptures__, termCaptures__, rtn.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Signature &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Signature &) const;
  Signature(Sym name, std::vector<Type::Var> tpeVars, std::optional<Type::Any> receiver, std::vector<Type::Any> args,
            std::vector<Type::Any> moduleCaptures, std::vector<Type::Any> termCaptures, Type::Any rtn) noexcept;
};

namespace FunctionVisibility {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const FunctionVisibility::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const FunctionVisibility::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Internal : FunctionVisibility::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Internal>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Internal modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Internal>) {
      return f(*this);
    }
    return FunctionVisibility::Internal();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const FunctionVisibility::Internal &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const FunctionVisibility::Internal &) const;
  Internal();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Exported : FunctionVisibility::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Exported>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Exported modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Exported>) {
      return f(*this);
    }
    return FunctionVisibility::Exported();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const FunctionVisibility::Exported &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const FunctionVisibility::Exported &) const;
  Exported();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace FunctionVisibility
namespace FunctionFpMode {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const FunctionFpMode::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const FunctionFpMode::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Relaxed : FunctionFpMode::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Relaxed>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Relaxed modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Relaxed>) {
      return f(*this);
    }
    return FunctionFpMode::Relaxed();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const FunctionFpMode::Relaxed &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const FunctionFpMode::Relaxed &) const;
  Relaxed();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Strict : FunctionFpMode::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Strict>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Strict modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Strict>) {
      return f(*this);
    }
    return FunctionFpMode::Strict();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const FunctionFpMode::Strict &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const FunctionFpMode::Strict &) const;
  Strict();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace FunctionFpMode
namespace FunctionAffinity {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const FunctionAffinity::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const FunctionAffinity::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Offload : FunctionAffinity::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Offload>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Offload modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Offload>) {
      return f(*this);
    }
    return FunctionAffinity::Offload();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const FunctionAffinity::Offload &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const FunctionAffinity::Offload &) const;
  Offload();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Host : FunctionAffinity::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Host>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Host modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Host>) {
      return f(*this);
    }
    return FunctionAffinity::Host();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const FunctionAffinity::Host &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const FunctionAffinity::Host &) const;
  Host();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace FunctionAffinity
namespace ArgAccess {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const ArgAccess::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const ArgAccess::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Read : ArgAccess::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Read>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Read modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Read>) {
      return f(*this);
    }
    return ArgAccess::Read();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ArgAccess::Read &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const ArgAccess::Read &) const;
  Read();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Write : ArgAccess::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Write>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Write modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Write>) {
      return f(*this);
    }
    return ArgAccess::Write();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ArgAccess::Write &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const ArgAccess::Write &) const;
  Write();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT ReadWrite : ArgAccess::Base {
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ReadWrite>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT ReadWrite modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ReadWrite>) {
      return f(*this);
    }
    return ArgAccess::ReadWrite();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ArgAccess::ReadWrite &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const ArgAccess::ReadWrite &) const;
  ReadWrite();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace ArgAccess
namespace ArgSizeExpr {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const ArgSizeExpr::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const ArgSizeExpr::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Param : ArgSizeExpr::Base {
  int32_t index;
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT ArgSizeExpr::Param withIndex(const int32_t &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Param>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Param modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Param>) {
      return f(*this);
    }
    return ArgSizeExpr::Param(index);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ArgSizeExpr::Param &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const ArgSizeExpr::Param &) const;
  explicit Param(int32_t index) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Const : ArgSizeExpr::Base {
  int64_t value;
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT ArgSizeExpr::Const withValue(const int64_t &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Const>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Const modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Const>) {
      return f(*this);
    }
    return ArgSizeExpr::Const(value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ArgSizeExpr::Const &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const ArgSizeExpr::Const &) const;
  explicit Const(int64_t value) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Add : ArgSizeExpr::Base {
  ArgSizeExpr::Any lhs;
  ArgSizeExpr::Any rhs;
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT ArgSizeExpr::Add withLhs(const ArgSizeExpr::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT ArgSizeExpr::Add withRhs(const ArgSizeExpr::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Add>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    lhs.collect_where<T, U>(results_, f);
    rhs.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Add modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Add>) {
      return f(*this);
    }
    return ArgSizeExpr::Add(lhs.modify_all<T>(f), rhs.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ArgSizeExpr::Add &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const ArgSizeExpr::Add &) const;
  Add(ArgSizeExpr::Any lhs, ArgSizeExpr::Any rhs) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Mul : ArgSizeExpr::Base {
  ArgSizeExpr::Any lhs;
  ArgSizeExpr::Any rhs;
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT ArgSizeExpr::Mul withLhs(const ArgSizeExpr::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT ArgSizeExpr::Mul withRhs(const ArgSizeExpr::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Mul>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    lhs.collect_where<T, U>(results_, f);
    rhs.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Mul modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Mul>) {
      return f(*this);
    }
    return ArgSizeExpr::Mul(lhs.modify_all<T>(f), rhs.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ArgSizeExpr::Mul &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const ArgSizeExpr::Mul &) const;
  Mul(ArgSizeExpr::Any lhs, ArgSizeExpr::Any rhs) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Min : ArgSizeExpr::Base {
  ArgSizeExpr::Any lhs;
  ArgSizeExpr::Any rhs;
  constexpr static uint32_t variant_id = 4;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT ArgSizeExpr::Min withLhs(const ArgSizeExpr::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT ArgSizeExpr::Min withRhs(const ArgSizeExpr::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Min>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    lhs.collect_where<T, U>(results_, f);
    rhs.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Min modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Min>) {
      return f(*this);
    }
    return ArgSizeExpr::Min(lhs.modify_all<T>(f), rhs.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ArgSizeExpr::Min &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const ArgSizeExpr::Min &) const;
  Min(ArgSizeExpr::Any lhs, ArgSizeExpr::Any rhs) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Result : ArgSizeExpr::Base {
  ArgSizeExpr::Any bound;
  constexpr static uint32_t variant_id = 5;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT ArgSizeExpr::Result withBound(const ArgSizeExpr::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Result>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    bound.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Result modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Result>) {
      return f(*this);
    }
    return ArgSizeExpr::Result(bound.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ArgSizeExpr::Result &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const ArgSizeExpr::Result &) const;
  explicit Result(ArgSizeExpr::Any bound) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace ArgSizeExpr
namespace ArgExtent {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const ArgExtent::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const ArgExtent::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Elements : ArgExtent::Base {
  ArgSizeExpr::Any size;
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT ArgExtent::Elements withSize(const ArgSizeExpr::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Elements>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    size.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Elements modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Elements>) {
      return f(*this);
    }
    return ArgExtent::Elements(size.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ArgExtent::Elements &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const ArgExtent::Elements &) const;
  explicit Elements(ArgSizeExpr::Any size) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Bytes : ArgExtent::Base {
  ArgSizeExpr::Any size;
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  [[nodiscard]] POLYREGION_EXPORT ArgExtent::Bytes withSize(const ArgSizeExpr::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Bytes>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    size.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Bytes modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Bytes>) {
      return f(*this);
    }
    return ArgExtent::Bytes(size.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ArgExtent::Bytes &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const ArgExtent::Bytes &) const;
  explicit Bytes(ArgSizeExpr::Any size) noexcept;
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace ArgExtent

struct POLYREGION_EXPORT ArgBoundary {
  ArgAccess::Any access;
  ArgExtent::Any extent;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT ArgBoundary withAccess(const ArgAccess::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT ArgBoundary withExtent(const ArgExtent::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ArgBoundary>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    access.collect_where<T, U>(results_, f);
    extent.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT ArgBoundary modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ArgBoundary>) {
      return f(*this);
    }
    return ArgBoundary(access.modify_all<T>(f), extent.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const ArgBoundary &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ArgBoundary &) const;
  ArgBoundary(ArgAccess::Any access, ArgExtent::Any extent) noexcept;
};

struct POLYREGION_EXPORT Arg {
  Named named;
  std::optional<SourcePosition> pos;
  std::optional<ArgBoundary> boundary;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT Arg withNamed(const Named &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Arg withPos(const std::optional<SourcePosition> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Arg withBoundary(const std::optional<ArgBoundary> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Arg>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    named.collect_where<T, U>(results_, f);
    if (pos) {
      (*pos).collect_where<T, U>(results_, f);
    }
    if (boundary) {
      (*boundary).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Arg modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Arg>) {
      return f(*this);
    }
    std::optional<SourcePosition> pos__;
    if (pos) {
      pos__ = (*pos).modify_all<T>(f);
    }
    std::optional<ArgBoundary> boundary__;
    if (boundary) {
      boundary__ = (*boundary).modify_all<T>(f);
    }
    return Arg(named.modify_all<T>(f), pos__, boundary__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Arg &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Arg &) const;
  Arg(Named named, std::optional<SourcePosition> pos = {}, std::optional<ArgBoundary> boundary = {}) noexcept;
};

struct POLYREGION_EXPORT FunctionDecl {
  Sym name;
  std::vector<Type::Var> tpeVars;
  std::optional<Arg> receiver;
  std::vector<Arg> args;
  std::vector<Arg> moduleCaptures;
  std::vector<Arg> termCaptures;
  Type::Any rtn;
  FunctionAffinity::Any affinity;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT FunctionDecl withName(const Sym &v_) const;
  [[nodiscard]] POLYREGION_EXPORT FunctionDecl withTpeVars(const std::vector<Type::Var> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT FunctionDecl withReceiver(const std::optional<Arg> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT FunctionDecl withArgs(const std::vector<Arg> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT FunctionDecl withModuleCaptures(const std::vector<Arg> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT FunctionDecl withTermCaptures(const std::vector<Arg> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT FunctionDecl withRtn(const Type::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT FunctionDecl withAffinity(const FunctionAffinity::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, FunctionDecl>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    name.collect_where<T, U>(results_, f);
    for (auto it = tpeVars.begin(); it != tpeVars.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    if (receiver) {
      (*receiver).collect_where<T, U>(results_, f);
    }
    for (auto it = args.begin(); it != args.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = moduleCaptures.begin(); it != moduleCaptures.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = termCaptures.begin(); it != termCaptures.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    rtn.collect_where<T, U>(results_, f);
    affinity.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT FunctionDecl modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, FunctionDecl>) {
      return f(*this);
    }
    std::vector<Type::Var> tpeVars__;
    for (auto it = tpeVars.begin(); it != tpeVars.end(); ++it) {
      tpeVars__.emplace_back((*it).modify_all<T>(f));
    }
    std::optional<Arg> receiver__;
    if (receiver) {
      receiver__ = (*receiver).modify_all<T>(f);
    }
    std::vector<Arg> args__;
    for (auto it = args.begin(); it != args.end(); ++it) {
      args__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<Arg> moduleCaptures__;
    for (auto it = moduleCaptures.begin(); it != moduleCaptures.end(); ++it) {
      moduleCaptures__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<Arg> termCaptures__;
    for (auto it = termCaptures.begin(); it != termCaptures.end(); ++it) {
      termCaptures__.emplace_back((*it).modify_all<T>(f));
    }
    return FunctionDecl(name.modify_all<T>(f), tpeVars__, receiver__, args__, moduleCaptures__, termCaptures__, rtn.modify_all<T>(f),
                        affinity.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const FunctionDecl &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const FunctionDecl &) const;
  FunctionDecl(Sym name, std::vector<Type::Var> tpeVars, std::optional<Arg> receiver, std::vector<Arg> args,
               std::vector<Arg> moduleCaptures, std::vector<Arg> termCaptures, Type::Any rtn, FunctionAffinity::Any affinity) noexcept;
};

namespace CallConvention {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const CallConvention::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const CallConvention::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT RegularCall : CallConvention::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RegularCall>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT RegularCall modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, RegularCall>) {
      return f(*this);
    }
    return CallConvention::RegularCall();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const CallConvention::RegularCall &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const CallConvention::RegularCall &) const;
  RegularCall();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT OffloadEntry : CallConvention::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, OffloadEntry>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT OffloadEntry modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, OffloadEntry>) {
      return f(*this);
    }
    return CallConvention::OffloadEntry();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const CallConvention::OffloadEntry &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const CallConvention::OffloadEntry &) const;
  OffloadEntry();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace CallConvention

struct POLYREGION_EXPORT Function {
  FunctionDecl decl;
  std::vector<Stmt::Any> body;
  FunctionVisibility::Any visibility;
  FunctionFpMode::Any fpMode;
  CallConvention::Any convention;
  std::optional<Sym> implements;
  std::vector<std::string> requiredCapabilities;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT Function withDecl(const FunctionDecl &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Function withBody(const std::vector<Stmt::Any> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Function withVisibility(const FunctionVisibility::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Function withFpMode(const FunctionFpMode::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Function withConvention(const CallConvention::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Function withImplements(const std::optional<Sym> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Function withRequiredCapabilities(const std::vector<std::string> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Function>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    decl.collect_where<T, U>(results_, f);
    for (auto it = body.begin(); it != body.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    visibility.collect_where<T, U>(results_, f);
    fpMode.collect_where<T, U>(results_, f);
    convention.collect_where<T, U>(results_, f);
    if (implements) {
      (*implements).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Function modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Function>) {
      return f(*this);
    }
    std::vector<Stmt::Any> body__;
    for (auto it = body.begin(); it != body.end(); ++it) {
      body__.emplace_back((*it).modify_all<T>(f));
    }
    std::optional<Sym> implements__;
    if (implements) {
      implements__ = (*implements).modify_all<T>(f);
    }
    return Function(decl.modify_all<T>(f), body__, visibility.modify_all<T>(f), fpMode.modify_all<T>(f), convention.modify_all<T>(f),
                    implements__, requiredCapabilities);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Function &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Function &) const;
  Function(FunctionDecl decl, std::vector<Stmt::Any> body, FunctionVisibility::Any visibility, FunctionFpMode::Any fpMode,
           CallConvention::Any convention, std::optional<Sym> implements = {}, std::vector<std::string> requiredCapabilities = {}) noexcept;
};

namespace UnionTagTest {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const UnionTagTest::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const UnionTagTest::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Eq : UnionTagTest::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Eq>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Eq modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Eq>) {
      return f(*this);
    }
    return UnionTagTest::Eq();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const UnionTagTest::Eq &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const UnionTagTest::Eq &) const;
  Eq();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Ne : UnionTagTest::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Ne>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Ne modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Ne>) {
      return f(*this);
    }
    return UnionTagTest::Ne();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const UnionTagTest::Ne &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const UnionTagTest::Ne &) const;
  Ne();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Lt : UnionTagTest::Base {
  constexpr static uint32_t variant_id = 2;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Lt>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Lt modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Lt>) {
      return f(*this);
    }
    return UnionTagTest::Lt();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const UnionTagTest::Lt &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const UnionTagTest::Lt &) const;
  Lt();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT Ge : UnionTagTest::Base {
  constexpr static uint32_t variant_id = 3;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Ge>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Ge modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Ge>) {
      return f(*this);
    }
    return UnionTagTest::Ge();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const UnionTagTest::Ge &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const UnionTagTest::Ge &) const;
  Ge();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace UnionTagTest

struct POLYREGION_EXPORT UnionTag {
  int32_t offsetInBytes;
  int32_t widthInBytes;
  int64_t mask;
  int64_t value;
  UnionTagTest::Any test;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT UnionTag withOffsetInBytes(const int32_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT UnionTag withWidthInBytes(const int32_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT UnionTag withMask(const int64_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT UnionTag withValue(const int64_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT UnionTag withTest(const UnionTagTest::Any &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, UnionTag>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    test.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT UnionTag modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, UnionTag>) {
      return f(*this);
    }
    return UnionTag(offsetInBytes, widthInBytes, mask, value, test.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const UnionTag &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const UnionTag &) const;
  UnionTag(int32_t offsetInBytes, int32_t widthInBytes, int64_t mask, int64_t value, UnionTagTest::Any test) noexcept;
};

struct POLYREGION_EXPORT StructDef {
  Sym name;
  std::vector<Type::Var> tpeVars;
  std::vector<Named> members;
  std::vector<Type::Struct> parents;
  bool isUnion;
  std::optional<UnionTag> unionTag;
  std::vector<std::string> readOnlyMembers;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT StructDef withName(const Sym &v_) const;
  [[nodiscard]] POLYREGION_EXPORT StructDef withTpeVars(const std::vector<Type::Var> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT StructDef withMembers(const std::vector<Named> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT StructDef withParents(const std::vector<Type::Struct> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT StructDef withIsUnion(const bool &v_) const;
  [[nodiscard]] POLYREGION_EXPORT StructDef withUnionTag(const std::optional<UnionTag> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT StructDef withReadOnlyMembers(const std::vector<std::string> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, StructDef>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    name.collect_where<T, U>(results_, f);
    for (auto it = tpeVars.begin(); it != tpeVars.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = members.begin(); it != members.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = parents.begin(); it != parents.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    if (unionTag) {
      (*unionTag).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT StructDef modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, StructDef>) {
      return f(*this);
    }
    std::vector<Type::Var> tpeVars__;
    for (auto it = tpeVars.begin(); it != tpeVars.end(); ++it) {
      tpeVars__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<Named> members__;
    for (auto it = members.begin(); it != members.end(); ++it) {
      members__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<Type::Struct> parents__;
    for (auto it = parents.begin(); it != parents.end(); ++it) {
      parents__.emplace_back((*it).modify_all<T>(f));
    }
    std::optional<UnionTag> unionTag__;
    if (unionTag) {
      unionTag__ = (*unionTag).modify_all<T>(f);
    }
    return StructDef(name.modify_all<T>(f), tpeVars__, members__, parents__, isUnion, unionTag__, readOnlyMembers);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const StructDef &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const StructDef &) const;
  StructDef(Sym name, std::vector<Type::Var> tpeVars, std::vector<Named> members, std::vector<Type::Struct> parents, bool isUnion,
            std::optional<UnionTag> unionTag = {}, std::vector<std::string> readOnlyMembers = {}) noexcept;
};

struct POLYREGION_EXPORT Mirror {
  Sym source;
  std::vector<Sym> sourceParents;
  StructDef structDef;
  std::vector<Function> functions;
  std::vector<StructDef> dependencies;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT Mirror withSource(const Sym &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Mirror withSourceParents(const std::vector<Sym> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Mirror withStructDef(const StructDef &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Mirror withFunctions(const std::vector<Function> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Mirror withDependencies(const std::vector<StructDef> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Mirror>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    source.collect_where<T, U>(results_, f);
    for (auto it = sourceParents.begin(); it != sourceParents.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    structDef.collect_where<T, U>(results_, f);
    for (auto it = functions.begin(); it != functions.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = dependencies.begin(); it != dependencies.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Mirror modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Mirror>) {
      return f(*this);
    }
    std::vector<Sym> sourceParents__;
    for (auto it = sourceParents.begin(); it != sourceParents.end(); ++it) {
      sourceParents__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<Function> functions__;
    for (auto it = functions.begin(); it != functions.end(); ++it) {
      functions__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<StructDef> dependencies__;
    for (auto it = dependencies.begin(); it != dependencies.end(); ++it) {
      dependencies__.emplace_back((*it).modify_all<T>(f));
    }
    return Mirror(source.modify_all<T>(f), sourceParents__, structDef.modify_all<T>(f), functions__, dependencies__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Mirror &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Mirror &) const;
  Mirror(Sym source, std::vector<Sym> sourceParents, StructDef structDef, std::vector<Function> functions = {},
         std::vector<StructDef> dependencies = {}) noexcept;
};

namespace PassPhase {

struct POLYREGION_EXPORT Base {
  [[nodiscard]] POLYREGION_EXPORT virtual uint32_t id() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual size_t hash_code() const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator==(const PassPhase::Base &) const = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual bool operator<(const PassPhase::Base &) const = 0;

protected:
  Base();
};

struct POLYREGION_EXPORT Initial : PassPhase::Base {
  constexpr static uint32_t variant_id = 0;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Initial>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Initial modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Initial>) {
      return f(*this);
    }
    return PassPhase::Initial();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const PassPhase::Initial &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const PassPhase::Initial &) const;
  Initial();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};

struct POLYREGION_EXPORT PostMono : PassPhase::Base {
  constexpr static uint32_t variant_id = 1;
  [[nodiscard]] POLYREGION_EXPORT uint32_t id() const override;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const override;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PostMono>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT PostMono modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PostMono>) {
      return f(*this);
    }
    return PassPhase::PostMono();
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const PassPhase::PostMono &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const Base &) const override;
  [[nodiscard]] POLYREGION_EXPORT bool operator<(const PassPhase::PostMono &) const;
  PostMono();
  POLYREGION_EXPORT operator Any() const;
  [[nodiscard]] POLYREGION_EXPORT Any widen() const;
};
} // namespace PassPhase

struct POLYREGION_EXPORT MetaEntry {
  std::string key;
  std::string value;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT MetaEntry withKey(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT MetaEntry withValue(const std::string &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, MetaEntry>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT MetaEntry modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, MetaEntry>) {
      return f(*this);
    }
    return MetaEntry(key, value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const MetaEntry &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const MetaEntry &) const;
  MetaEntry(std::string key, std::string value) noexcept;
};

struct POLYREGION_EXPORT Program {
  std::optional<Function> entry;
  std::vector<Function> functions;
  std::vector<StructDef> defs;
  PassPhase::Any phase;
  std::vector<MetaEntry> metadata;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT Program withEntry(const std::optional<Function> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Program withFunctions(const std::vector<Function> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Program withDefs(const std::vector<StructDef> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Program withPhase(const PassPhase::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Program withMetadata(const std::vector<MetaEntry> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Program>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    if (entry) {
      (*entry).collect_where<T, U>(results_, f);
    }
    for (auto it = functions.begin(); it != functions.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = defs.begin(); it != defs.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    phase.collect_where<T, U>(results_, f);
    for (auto it = metadata.begin(); it != metadata.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Program modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Program>) {
      return f(*this);
    }
    std::optional<Function> entry__;
    if (entry) {
      entry__ = (*entry).modify_all<T>(f);
    }
    std::vector<Function> functions__;
    for (auto it = functions.begin(); it != functions.end(); ++it) {
      functions__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<StructDef> defs__;
    for (auto it = defs.begin(); it != defs.end(); ++it) {
      defs__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<MetaEntry> metadata__;
    for (auto it = metadata.begin(); it != metadata.end(); ++it) {
      metadata__.emplace_back((*it).modify_all<T>(f));
    }
    return Program(entry__, functions__, defs__, phase.modify_all<T>(f), metadata__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Program &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Program &) const;
  Program(std::optional<Function> entry, std::vector<Function> functions, std::vector<StructDef> defs, PassPhase::Any phase,
          std::vector<MetaEntry> metadata = {}) noexcept;
};

struct POLYREGION_EXPORT StructLayoutMember {
  Named name;
  int64_t offsetInBytes;
  int64_t sizeInBytes;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT StructLayoutMember withName(const Named &v_) const;
  [[nodiscard]] POLYREGION_EXPORT StructLayoutMember withOffsetInBytes(const int64_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT StructLayoutMember withSizeInBytes(const int64_t &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, StructLayoutMember>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    name.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT StructLayoutMember modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, StructLayoutMember>) {
      return f(*this);
    }
    return StructLayoutMember(name.modify_all<T>(f), offsetInBytes, sizeInBytes);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const StructLayoutMember &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const StructLayoutMember &) const;
  StructLayoutMember(Named name, int64_t offsetInBytes, int64_t sizeInBytes) noexcept;
};

struct POLYREGION_EXPORT StructLayout {
  std::string name;
  int64_t sizeInBytes;
  int64_t alignment;
  std::vector<StructLayoutMember> members;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT StructLayout withName(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT StructLayout withSizeInBytes(const int64_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT StructLayout withAlignment(const int64_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT StructLayout withMembers(const std::vector<StructLayoutMember> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, StructLayout>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    for (auto it = members.begin(); it != members.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT StructLayout modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, StructLayout>) {
      return f(*this);
    }
    std::vector<StructLayoutMember> members__;
    for (auto it = members.begin(); it != members.end(); ++it) {
      members__.emplace_back((*it).modify_all<T>(f));
    }
    return StructLayout(name, sizeInBytes, alignment, members__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const StructLayout &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const StructLayout &) const;
  StructLayout(std::string name, int64_t sizeInBytes, int64_t alignment, std::vector<StructLayoutMember> members = {}) noexcept;
};

struct POLYREGION_EXPORT CompileEvent {
  int64_t epochMillis;
  int64_t elapsedNanos;
  std::string name;
  std::string data;
  std::vector<CompileEvent> items;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT CompileEvent withEpochMillis(const int64_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileEvent withElapsedNanos(const int64_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileEvent withName(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileEvent withData(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileEvent withItems(const std::vector<CompileEvent> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, CompileEvent>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    for (auto it = items.begin(); it != items.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT CompileEvent modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, CompileEvent>) {
      return f(*this);
    }
    std::vector<CompileEvent> items__;
    for (auto it = items.begin(); it != items.end(); ++it) {
      items__.emplace_back((*it).modify_all<T>(f));
    }
    return CompileEvent(epochMillis, elapsedNanos, name, data, items__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const CompileEvent &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const CompileEvent &) const;
  CompileEvent(int64_t epochMillis, int64_t elapsedNanos, std::string name, std::string data,
               std::vector<CompileEvent> items = {}) noexcept;
};

struct POLYREGION_EXPORT PassArg {
  std::string name;
  std::string value;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT PassArg withName(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT PassArg withValue(const std::string &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PassArg>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT PassArg modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PassArg>) {
      return f(*this);
    }
    return PassArg(name, value);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const PassArg &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const PassArg &) const;
  PassArg(std::string name, std::string value) noexcept;
};

struct POLYREGION_EXPORT PassSpec {
  std::string name;
  std::vector<PassArg> args;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT PassSpec withName(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT PassSpec withArgs(const std::vector<PassArg> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PassSpec>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    for (auto it = args.begin(); it != args.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT PassSpec modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PassSpec>) {
      return f(*this);
    }
    std::vector<PassArg> args__;
    for (auto it = args.begin(); it != args.end(); ++it) {
      args__.emplace_back((*it).modify_all<T>(f));
    }
    return PassSpec(name, args__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const PassSpec &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const PassSpec &) const;
  PassSpec(std::string name, std::vector<PassArg> args = {}) noexcept;
};

struct POLYREGION_EXPORT PassPipeline {
  std::vector<PassSpec> steps;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT PassPipeline withSteps(const std::vector<PassSpec> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PassPipeline>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    for (auto it = steps.begin(); it != steps.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT PassPipeline modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PassPipeline>) {
      return f(*this);
    }
    std::vector<PassSpec> steps__;
    for (auto it = steps.begin(); it != steps.end(); ++it) {
      steps__.emplace_back((*it).modify_all<T>(f));
    }
    return PassPipeline(steps__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const PassPipeline &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const PassPipeline &) const;
  explicit PassPipeline(std::vector<PassSpec> steps = {}) noexcept;
};

struct POLYREGION_EXPORT PassRunResult {
  Program program;
  CompileEvent event;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT PassRunResult withProgram(const Program &v_) const;
  [[nodiscard]] POLYREGION_EXPORT PassRunResult withEvent(const CompileEvent &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PassRunResult>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    program.collect_where<T, U>(results_, f);
    event.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT PassRunResult modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PassRunResult>) {
      return f(*this);
    }
    return PassRunResult(program.modify_all<T>(f), event.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const PassRunResult &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const PassRunResult &) const;
  PassRunResult(Program program, CompileEvent event) noexcept;
};

struct POLYREGION_EXPORT CompileResult {
  std::optional<std::vector<int8_t>> binary;
  std::vector<std::string> features;
  std::vector<CompileEvent> events;
  std::vector<StructLayout> layouts;
  std::string messages;
  std::vector<Named> entryArgs;
  std::vector<std::string> scratch;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT CompileResult withBinary(const std::optional<std::vector<int8_t>> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileResult withFeatures(const std::vector<std::string> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileResult withEvents(const std::vector<CompileEvent> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileResult withLayouts(const std::vector<StructLayout> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileResult withMessages(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileResult withEntryArgs(const std::vector<Named> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileResult withScratch(const std::vector<std::string> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, CompileResult>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    for (auto it = events.begin(); it != events.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = layouts.begin(); it != layouts.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = entryArgs.begin(); it != entryArgs.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT CompileResult modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, CompileResult>) {
      return f(*this);
    }
    std::vector<CompileEvent> events__;
    for (auto it = events.begin(); it != events.end(); ++it) {
      events__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<StructLayout> layouts__;
    for (auto it = layouts.begin(); it != layouts.end(); ++it) {
      layouts__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<Named> entryArgs__;
    for (auto it = entryArgs.begin(); it != entryArgs.end(); ++it) {
      entryArgs__.emplace_back((*it).modify_all<T>(f));
    }
    return CompileResult(binary, features, events__, layouts__, messages, entryArgs__, scratch);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const CompileResult &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const CompileResult &) const;
  CompileResult(std::optional<std::vector<int8_t>> binary, std::vector<std::string> features, std::vector<CompileEvent> events,
                std::vector<StructLayout> layouts, std::string messages, std::vector<Named> entryArgs = {},
                std::vector<std::string> scratch = {}) noexcept;
};

struct POLYREGION_EXPORT Interface {
  Sym name;
  std::vector<FunctionDecl> declarations;
  std::vector<MetaEntry> metadata;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT Interface withName(const Sym &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Interface withDeclarations(const std::vector<FunctionDecl> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Interface withMetadata(const std::vector<MetaEntry> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Interface>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    name.collect_where<T, U>(results_, f);
    for (auto it = declarations.begin(); it != declarations.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = metadata.begin(); it != metadata.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Interface modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Interface>) {
      return f(*this);
    }
    std::vector<FunctionDecl> declarations__;
    for (auto it = declarations.begin(); it != declarations.end(); ++it) {
      declarations__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<MetaEntry> metadata__;
    for (auto it = metadata.begin(); it != metadata.end(); ++it) {
      metadata__.emplace_back((*it).modify_all<T>(f));
    }
    return Interface(name.modify_all<T>(f), declarations__, metadata__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Interface &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Interface &) const;
  Interface(Sym name, std::vector<FunctionDecl> declarations = {}, std::vector<MetaEntry> metadata = {}) noexcept;
};

struct POLYREGION_EXPORT Package {
  Interface interface;
  Program program;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT Package withInterface(const Interface &v_) const;
  [[nodiscard]] POLYREGION_EXPORT Package withProgram(const Program &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Package>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    interface.collect_where<T, U>(results_, f);
    program.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT Package modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, Package>) {
      return f(*this);
    }
    return Package(interface.modify_all<T>(f), program.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const Package &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const Package &) const;
  Package(Interface interface, Program program) noexcept;
};

struct POLYREGION_EXPORT ProgramTypeSize {
  Type::Any tpe;
  int32_t sizeInBytes;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT ProgramTypeSize withTpe(const Type::Any &v_) const;
  [[nodiscard]] POLYREGION_EXPORT ProgramTypeSize withSizeInBytes(const int32_t &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ProgramTypeSize>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    tpe.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT ProgramTypeSize modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ProgramTypeSize>) {
      return f(*this);
    }
    return ProgramTypeSize(tpe.modify_all<T>(f), sizeInBytes);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const ProgramTypeSize &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ProgramTypeSize &) const;
  ProgramTypeSize(Type::Any tpe, int32_t sizeInBytes) noexcept;
};

struct POLYREGION_EXPORT ProgramLinkRequest {
  std::vector<Package> packages;
  Program consumer;
  std::vector<std::string> capabilities;
  std::vector<ProgramTypeSize> typeSizes;
  std::optional<int32_t> stackDepth;
  bool logicalAddressing;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT ProgramLinkRequest withPackages(const std::vector<Package> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT ProgramLinkRequest withConsumer(const Program &v_) const;
  [[nodiscard]] POLYREGION_EXPORT ProgramLinkRequest withCapabilities(const std::vector<std::string> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT ProgramLinkRequest withTypeSizes(const std::vector<ProgramTypeSize> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT ProgramLinkRequest withStackDepth(const std::optional<int32_t> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT ProgramLinkRequest withLogicalAddressing(const bool &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ProgramLinkRequest>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    for (auto it = packages.begin(); it != packages.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    consumer.collect_where<T, U>(results_, f);
    for (auto it = typeSizes.begin(); it != typeSizes.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT ProgramLinkRequest modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, ProgramLinkRequest>) {
      return f(*this);
    }
    std::vector<Package> packages__;
    for (auto it = packages.begin(); it != packages.end(); ++it) {
      packages__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<ProgramTypeSize> typeSizes__;
    for (auto it = typeSizes.begin(); it != typeSizes.end(); ++it) {
      typeSizes__.emplace_back((*it).modify_all<T>(f));
    }
    return ProgramLinkRequest(packages__, consumer.modify_all<T>(f), capabilities, typeSizes__, stackDepth, logicalAddressing);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const ProgramLinkRequest &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const ProgramLinkRequest &) const;
  ProgramLinkRequest(std::vector<Package> packages, Program consumer, std::vector<std::string> capabilities,
                     std::vector<ProgramTypeSize> typeSizes, std::optional<int32_t> stackDepth, bool logicalAddressing) noexcept;
};

struct POLYREGION_EXPORT PackageFragment {
  std::string identity;
  Program program;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT PackageFragment withIdentity(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT PackageFragment withProgram(const Program &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PackageFragment>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    program.collect_where<T, U>(results_, f);
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT PackageFragment modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PackageFragment>) {
      return f(*this);
    }
    return PackageFragment(identity, program.modify_all<T>(f));
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const PackageFragment &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const PackageFragment &) const;
  PackageFragment(std::string identity, Program program) noexcept;
};

struct POLYREGION_EXPORT PackageLinkRequest {
  Interface interface;
  std::vector<PackageFragment> fragments;
  std::vector<std::string> capabilities;
  bool pruneUnimplementedDeclarations;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT PackageLinkRequest withInterface(const Interface &v_) const;
  [[nodiscard]] POLYREGION_EXPORT PackageLinkRequest withFragments(const std::vector<PackageFragment> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT PackageLinkRequest withCapabilities(const std::vector<std::string> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT PackageLinkRequest withPruneUnimplementedDeclarations(const bool &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PackageLinkRequest>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    interface.collect_where<T, U>(results_, f);
    for (auto it = fragments.begin(); it != fragments.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT PackageLinkRequest modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, PackageLinkRequest>) {
      return f(*this);
    }
    std::vector<PackageFragment> fragments__;
    for (auto it = fragments.begin(); it != fragments.end(); ++it) {
      fragments__.emplace_back((*it).modify_all<T>(f));
    }
    return PackageLinkRequest(interface.modify_all<T>(f), fragments__, capabilities, pruneUnimplementedDeclarations);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const PackageLinkRequest &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const PackageLinkRequest &) const;
  PackageLinkRequest(Interface interface, std::vector<PackageFragment> fragments, std::vector<std::string> capabilities,
                     bool pruneUnimplementedDeclarations) noexcept;
};

struct POLYREGION_EXPORT CompileModule {
  std::string moduleName;
  int32_t format;
  int32_t kind;
  int32_t target;
  std::vector<std::string> features;
  std::vector<int8_t> image;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT CompileModule withModuleName(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileModule withFormat(const int32_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileModule withKind(const int32_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileModule withTarget(const int32_t &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileModule withFeatures(const std::vector<std::string> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileModule withImage(const std::vector<int8_t> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, CompileModule>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT CompileModule modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, CompileModule>) {
      return f(*this);
    }
    return CompileModule(moduleName, format, kind, target, features, image);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const CompileModule &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const CompileModule &) const;
  CompileModule(std::string moduleName, int32_t format, int32_t kind, int32_t target, std::vector<std::string> features = {},
                std::vector<int8_t> image = {}) noexcept;
};

struct POLYREGION_EXPORT CompileRoot {
  std::string name;
  std::vector<std::string> modules;
  std::vector<std::string> implementations;
  std::vector<std::string> unfit;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT CompileRoot withName(const std::string &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileRoot withModules(const std::vector<std::string> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileRoot withImplementations(const std::vector<std::string> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileRoot withUnfit(const std::vector<std::string> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, CompileRoot>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT CompileRoot modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, CompileRoot>) {
      return f(*this);
    }
    return CompileRoot(name, modules, implementations, unfit);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const CompileRoot &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const CompileRoot &) const;
  CompileRoot(std::string name, std::vector<std::string> modules = {}, std::vector<std::string> implementations = {},
              std::vector<std::string> unfit = {}) noexcept;
};

struct POLYREGION_EXPORT CompileBundle {
  std::vector<int8_t> hostObject;
  std::vector<CompileModule> remoteModules;
  std::vector<std::string> implementations;
  std::vector<std::string> unfit;
  std::vector<CompileRoot> roots;
  [[nodiscard]] POLYREGION_EXPORT size_t hash_code() const;
  [[nodiscard]] POLYREGION_EXPORT CompileBundle withHostObject(const std::vector<int8_t> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileBundle withRemoteModules(const std::vector<CompileModule> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileBundle withImplementations(const std::vector<std::string> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileBundle withUnfit(const std::vector<std::string> &v_) const;
  [[nodiscard]] POLYREGION_EXPORT CompileBundle withRoots(const std::vector<CompileRoot> &v_) const;
  template <typename T, typename U>
  POLYREGION_EXPORT void collect_where(std::vector<U> &results_, const std::function<std::optional<U>(const T &)> &f) const {
    if constexpr (std::is_same_v<T, CompileBundle>) {
      if (auto x_ = f(*this)) {
        results_.emplace_back(*x_);
      }
    }
    for (auto it = remoteModules.begin(); it != remoteModules.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
    for (auto it = roots.begin(); it != roots.end(); ++it) {
      (*it).collect_where<T, U>(results_, f);
    }
  }
  template <typename T, typename U>
  [[nodiscard]] POLYREGION_EXPORT std::vector<U> collect_where(const std::function<std::optional<U>(const T &)> &f) const {
    std::vector<U> results_;
    collect_where<T, U>(results_, f);
    return results_;
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::vector<T> collect_all() const {
    return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
  }
  template <typename T> [[nodiscard]] POLYREGION_EXPORT CompileBundle modify_all(const std::function<T(const T &)> &f) const {
    if constexpr (std::is_same_v<T, CompileBundle>) {
      return f(*this);
    }
    std::vector<CompileModule> remoteModules__;
    for (auto it = remoteModules.begin(); it != remoteModules.end(); ++it) {
      remoteModules__.emplace_back((*it).modify_all<T>(f));
    }
    std::vector<CompileRoot> roots__;
    for (auto it = roots.begin(); it != roots.end(); ++it) {
      roots__.emplace_back((*it).modify_all<T>(f));
    }
    return CompileBundle(hostObject, remoteModules__, implementations, unfit, roots__);
  }
  [[nodiscard]] POLYREGION_EXPORT bool operator!=(const CompileBundle &) const;
  [[nodiscard]] POLYREGION_EXPORT bool operator==(const CompileBundle &) const;
  CompileBundle(std::vector<int8_t> hostObject = {}, std::vector<CompileModule> remoteModules = {},
                std::vector<std::string> implementations = {}, std::vector<std::string> unfit = {},
                std::vector<CompileRoot> roots = {}) noexcept;
};

} // namespace polyregion::polyast
#ifndef _MSC_VER
  #pragma clang diagnostic pop // ide google-explicit-constructor
#endif
namespace polyregion::polyast::TypeKind {
using All = alternatives<None, Ref, Integral, Fractional>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::TypeKind::Any::is() const {
  static_assert((polyregion::polyast::TypeKind::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::TypeKind::Any::get() const {
  static_assert((polyregion::polyast::TypeKind::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::TypeKind::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::TypeKind::Any::collect_where(std::vector<U> &results_,
                                                                         const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::TypeKind::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::TypeKind::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::TypeKind::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::TypeKind::Any
polyregion::polyast::TypeKind::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::TypeKind::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::TypeKind::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::TypeSpace {
using All = alternatives<Global, Local, Private, Constant>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::TypeSpace::Any::is() const {
  static_assert((polyregion::polyast::TypeSpace::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::TypeSpace::Any::get() const {
  static_assert((polyregion::polyast::TypeSpace::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::TypeSpace::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::TypeSpace::Any::collect_where(std::vector<U> &results_,
                                                                          const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::TypeSpace::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::TypeSpace::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::TypeSpace::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::TypeSpace::Any
polyregion::polyast::TypeSpace::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::TypeSpace::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::TypeSpace::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::Type {
using All = alternatives<Float16, Float32, Float64, IntU8, IntU16, IntU32, IntU64, IntS8, IntS16, IntS32, IntS64, Nothing, Unit0, Bool1,
                         Struct, Ptr, Arr, Var, Exec, FnRef>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::Type::Any::is() const {
  static_assert((polyregion::polyast::Type::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::Type::Any::get() const {
  static_assert((polyregion::polyast::Type::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::Type::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::Type::Any::collect_where(std::vector<U> &results_,
                                                                     const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Type::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U> polyregion::polyast::Type::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::Type::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::Type::Any polyregion::polyast::Type::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Type::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::Type::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::PathStep {
using All = alternatives<Field, Deref, Index, IndexDyn>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::PathStep::Any::is() const {
  static_assert((polyregion::polyast::PathStep::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::PathStep::Any::get() const {
  static_assert((polyregion::polyast::PathStep::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::PathStep::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::PathStep::Any::collect_where(std::vector<U> &results_,
                                                                         const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::PathStep::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::PathStep::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::PathStep::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::PathStep::Any
polyregion::polyast::PathStep::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::PathStep::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::PathStep::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::Region {
using All = alternatives<Rooted, Opaque>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::Region::Any::is() const {
  static_assert((polyregion::polyast::Region::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::Region::Any::get() const {
  static_assert((polyregion::polyast::Region::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::Region::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::Region::Any::collect_where(std::vector<U> &results_,
                                                                       const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Region::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::Region::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::Region::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::Region::Any
polyregion::polyast::Region::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Region::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::Region::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::Term {
using All = alternatives<Float16Const, Float32Const, Float64Const, IntU8Const, IntU16Const, IntU32Const, IntU64Const, IntS8Const,
                         IntS16Const, IntS32Const, IntS64Const, Unit0Const, Bool1Const, NullPtrConst, StringConst, Poison, Defer, Select>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::Term::Any::is() const {
  static_assert((polyregion::polyast::Term::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::Term::Any::get() const {
  static_assert((polyregion::polyast::Term::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::Term::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::Term::Any::collect_where(std::vector<U> &results_,
                                                                     const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Term::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U> polyregion::polyast::Term::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::Term::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::Term::Any polyregion::polyast::Term::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Term::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::Term::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::Expr {
using All = alternatives<Alias, SpecOp, MathOp, IntrOp, Cast, BitCast, Index, RefTo, Alloc, Invoke, ForeignCall, OffsetOf, SizeOf>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::Expr::Any::is() const {
  static_assert((polyregion::polyast::Expr::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::Expr::Any::get() const {
  static_assert((polyregion::polyast::Expr::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::Expr::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::Expr::Any::collect_where(std::vector<U> &results_,
                                                                     const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Expr::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U> polyregion::polyast::Expr::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::Expr::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::Expr::Any polyregion::polyast::Expr::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Expr::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::Expr::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::AtomicOp {
using All = alternatives<Xchg, Add, Sub, And, Or, Xor, Min, Max>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::AtomicOp::Any::is() const {
  static_assert((polyregion::polyast::AtomicOp::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::AtomicOp::Any::get() const {
  static_assert((polyregion::polyast::AtomicOp::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::AtomicOp::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::AtomicOp::Any::collect_where(std::vector<U> &results_,
                                                                         const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::AtomicOp::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::AtomicOp::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::AtomicOp::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::AtomicOp::Any
polyregion::polyast::AtomicOp::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::AtomicOp::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::AtomicOp::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::MemScope {
using All = alternatives<Subgroup, Workgroup, Device, System>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::MemScope::Any::is() const {
  static_assert((polyregion::polyast::MemScope::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::MemScope::Any::get() const {
  static_assert((polyregion::polyast::MemScope::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::MemScope::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::MemScope::Any::collect_where(std::vector<U> &results_,
                                                                         const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::MemScope::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::MemScope::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::MemScope::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::MemScope::Any
polyregion::polyast::MemScope::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::MemScope::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::MemScope::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::MemOrder {
using All = alternatives<Relaxed, Acquire, Release, AcqRel, SeqCst>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::MemOrder::Any::is() const {
  static_assert((polyregion::polyast::MemOrder::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::MemOrder::Any::get() const {
  static_assert((polyregion::polyast::MemOrder::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::MemOrder::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::MemOrder::Any::collect_where(std::vector<U> &results_,
                                                                         const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::MemOrder::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::MemOrder::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::MemOrder::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::MemOrder::Any
polyregion::polyast::MemOrder::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::MemOrder::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::MemOrder::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::Direction {
using All = alternatives<LocalToRemote, RemoteToLocal, RemoteToRemote>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::Direction::Any::is() const {
  static_assert((polyregion::polyast::Direction::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::Direction::Any::get() const {
  static_assert((polyregion::polyast::Direction::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::Direction::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::Direction::Any::collect_where(std::vector<U> &results_,
                                                                          const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Direction::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::Direction::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::Direction::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::Direction::Any
polyregion::polyast::Direction::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Direction::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::Direction::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::Spec {
using All = alternatives<Assert, GpuBarrierGlobal, GpuBarrierLocal, GpuBarrierAll, GpuFenceGlobal, GpuFenceLocal, GpuFenceAll, GpuGlobalIdx,
                         GpuGlobalSize, GpuGroupIdx, GpuGroupSize, GpuLocalIdx, GpuLocalSize, GpuLaneIdx, GpuSubgroupSize, GpuShuffleDown,
                         GpuShuffleUp, GpuShuffleIdx, GpuShuffleXor, GpuSubgroupBarrier, GpuBallot, GpuVoteAny, GpuVoteAll, GpuAtomicRMW,
                         GpuAtomicCAS, GpuGroupReduce, GpuGroupInclusiveScan, GpuGroupExclusiveScan, GpuVolatileLoad, GpuVolatileStore,
                         RemoteLaunch, RemoteAlloc, RemoteTempAlloc, RemoteFree, RemoteMemcpy, RemoteSync, RemoteExtent>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::Spec::Any::is() const {
  static_assert((polyregion::polyast::Spec::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::Spec::Any::get() const {
  static_assert((polyregion::polyast::Spec::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::Spec::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::Spec::Any::collect_where(std::vector<U> &results_,
                                                                     const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Spec::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U> polyregion::polyast::Spec::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::Spec::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::Spec::Any polyregion::polyast::Spec::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Spec::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::Spec::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::Intr {
using All = alternatives<BNot, LogicNot, Pos, Neg, Add, Sub, Mul, Div, Rem, Min, Max, BAnd, BOr, BXor, BSL, BSR, BZSR, PopCount, LogicAnd,
                         LogicOr, LogicEq, LogicNeq, LogicLte, LogicGte, LogicLt, LogicGt>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::Intr::Any::is() const {
  static_assert((polyregion::polyast::Intr::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::Intr::Any::get() const {
  static_assert((polyregion::polyast::Intr::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::Intr::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::Intr::Any::collect_where(std::vector<U> &results_,
                                                                     const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Intr::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U> polyregion::polyast::Intr::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::Intr::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::Intr::Any polyregion::polyast::Intr::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Intr::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::Intr::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::Math {
using All = alternatives<Abs, Sin, Cos, Tan, Asin, Acos, Atan, Sinh, Cosh, Tanh, Signum, Round, Ceil, Floor, Rint, Sqrt, Cbrt, Exp, Expm1,
                         Log, Log1p, Log10, Pow, Atan2, Hypot, Fma>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::Math::Any::is() const {
  static_assert((polyregion::polyast::Math::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::Math::Any::get() const {
  static_assert((polyregion::polyast::Math::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::Math::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::Math::Any::collect_where(std::vector<U> &results_,
                                                                     const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Math::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U> polyregion::polyast::Math::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::Math::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::Math::Any polyregion::polyast::Math::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Math::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::Math::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::Stmt {
using All = alternatives<Var, Mut, Update, While, ForRange, Break, Cont, Cond, Return, Annotated, Try, Raise, Rethrow>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::Stmt::Any::is() const {
  static_assert((polyregion::polyast::Stmt::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::Stmt::Any::get() const {
  static_assert((polyregion::polyast::Stmt::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::Stmt::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::Stmt::Any::collect_where(std::vector<U> &results_,
                                                                     const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Stmt::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U> polyregion::polyast::Stmt::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::Stmt::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::Stmt::Any polyregion::polyast::Stmt::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::Stmt::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::Stmt::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::FunctionVisibility {
using All = alternatives<Internal, Exported>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::FunctionVisibility::Any::is() const {
  static_assert((polyregion::polyast::FunctionVisibility::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::FunctionVisibility::Any::get() const {
  static_assert((polyregion::polyast::FunctionVisibility::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::FunctionVisibility::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void
polyregion::polyast::FunctionVisibility::Any::collect_where(std::vector<U> &results_,
                                                            const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::FunctionVisibility::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::FunctionVisibility::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::FunctionVisibility::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::FunctionVisibility::Any
polyregion::polyast::FunctionVisibility::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::FunctionVisibility::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::FunctionVisibility::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::FunctionFpMode {
using All = alternatives<Relaxed, Strict>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::FunctionFpMode::Any::is() const {
  static_assert((polyregion::polyast::FunctionFpMode::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::FunctionFpMode::Any::get() const {
  static_assert((polyregion::polyast::FunctionFpMode::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::FunctionFpMode::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::FunctionFpMode::Any::collect_where(std::vector<U> &results_,
                                                                               const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::FunctionFpMode::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::FunctionFpMode::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::FunctionFpMode::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::FunctionFpMode::Any
polyregion::polyast::FunctionFpMode::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::FunctionFpMode::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::FunctionFpMode::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::FunctionAffinity {
using All = alternatives<Offload, Host>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::FunctionAffinity::Any::is() const {
  static_assert((polyregion::polyast::FunctionAffinity::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::FunctionAffinity::Any::get() const {
  static_assert((polyregion::polyast::FunctionAffinity::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::FunctionAffinity::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void
polyregion::polyast::FunctionAffinity::Any::collect_where(std::vector<U> &results_,
                                                          const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::FunctionAffinity::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::FunctionAffinity::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::FunctionAffinity::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::FunctionAffinity::Any
polyregion::polyast::FunctionAffinity::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::FunctionAffinity::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::FunctionAffinity::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::ArgAccess {
using All = alternatives<Read, Write, ReadWrite>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::ArgAccess::Any::is() const {
  static_assert((polyregion::polyast::ArgAccess::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::ArgAccess::Any::get() const {
  static_assert((polyregion::polyast::ArgAccess::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::ArgAccess::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::ArgAccess::Any::collect_where(std::vector<U> &results_,
                                                                          const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::ArgAccess::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::ArgAccess::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::ArgAccess::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::ArgAccess::Any
polyregion::polyast::ArgAccess::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::ArgAccess::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::ArgAccess::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::ArgSizeExpr {
using All = alternatives<Param, Const, Add, Mul, Min, Result>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::ArgSizeExpr::Any::is() const {
  static_assert((polyregion::polyast::ArgSizeExpr::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::ArgSizeExpr::Any::get() const {
  static_assert((polyregion::polyast::ArgSizeExpr::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::ArgSizeExpr::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::ArgSizeExpr::Any::collect_where(std::vector<U> &results_,
                                                                            const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::ArgSizeExpr::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::ArgSizeExpr::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::ArgSizeExpr::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::ArgSizeExpr::Any
polyregion::polyast::ArgSizeExpr::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::ArgSizeExpr::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::ArgSizeExpr::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::ArgExtent {
using All = alternatives<Elements, Bytes>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::ArgExtent::Any::is() const {
  static_assert((polyregion::polyast::ArgExtent::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::ArgExtent::Any::get() const {
  static_assert((polyregion::polyast::ArgExtent::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::ArgExtent::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::ArgExtent::Any::collect_where(std::vector<U> &results_,
                                                                          const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::ArgExtent::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::ArgExtent::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::ArgExtent::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::ArgExtent::Any
polyregion::polyast::ArgExtent::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::ArgExtent::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::ArgExtent::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::CallConvention {
using All = alternatives<RegularCall, OffloadEntry>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::CallConvention::Any::is() const {
  static_assert((polyregion::polyast::CallConvention::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::CallConvention::Any::get() const {
  static_assert((polyregion::polyast::CallConvention::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::CallConvention::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::CallConvention::Any::collect_where(std::vector<U> &results_,
                                                                               const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::CallConvention::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::CallConvention::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::CallConvention::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::CallConvention::Any
polyregion::polyast::CallConvention::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::CallConvention::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::CallConvention::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::UnionTagTest {
using All = alternatives<Eq, Ne, Lt, Ge>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::UnionTagTest::Any::is() const {
  static_assert((polyregion::polyast::UnionTagTest::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::UnionTagTest::Any::get() const {
  static_assert((polyregion::polyast::UnionTagTest::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::UnionTagTest::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::UnionTagTest::Any::collect_where(std::vector<U> &results_,
                                                                             const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::UnionTagTest::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::UnionTagTest::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::UnionTagTest::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::UnionTagTest::Any
polyregion::polyast::UnionTagTest::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::UnionTagTest::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::UnionTagTest::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace polyregion::polyast::PassPhase {
using All = alternatives<Initial, PostMono>;
}
template <typename T> constexpr POLYREGION_EXPORT bool polyregion::polyast::PassPhase::Any::is() const {
  static_assert((polyregion::polyast::PassPhase::All::contains<T>), "type not part of the variant");
  return T::variant_id == _v->id();
}
template <typename T> constexpr POLYREGION_EXPORT std::optional<T> polyregion::polyast::PassPhase::Any::get() const {
  static_assert((polyregion::polyast::PassPhase::All::contains<T>), "type not part of the variant");
  if (T::variant_id == _v->id()) return {*std::static_pointer_cast<T>(_v)};
  else return {};
}
template <typename... Fs> constexpr POLYREGION_EXPORT auto polyregion::polyast::PassPhase::Any::match_total(Fs &&...fs) const {
  using Ts = alternatives<std::decay_t<arg1_t<Fs>>...>;
  using Rs = alternatives<std::invoke_result_t<Fs, std::decay_t<arg1_t<Fs>>>...>;
  using R0 = typename Rs::template at<0>;
  static_assert(All::size == sizeof...(Fs), "match is not total as case count is not equal to variant's size");
  static_assert((All::contains<std::decay_t<arg1_t<Fs>>> && ...), "one or more cases not part of the variant");
  static_assert((Rs::template all<R0>), "all cases must return the same type");
  static_assert(Ts::all_unique, "one or more cases overlap");
  uint32_t id = _v->id();
  if constexpr (std::is_void_v<R0>) {
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return;
  } else {
    std::optional<R0> r;
    ([&]() -> bool {
      using T = std::decay_t<arg1_t<Fs>>;
      if (T::variant_id == id) {
        r = fs(*std::static_pointer_cast<T>(_v));
        return true;
      }
      return false;
    }() || ...);
    return *r;
  }
}
template <typename T, typename U>
POLYREGION_EXPORT void polyregion::polyast::PassPhase::Any::collect_where(std::vector<U> &results_,
                                                                          const std::function<std::optional<U>(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::PassPhase::Any>) {
    if (auto x_ = f(_v)) {
      results_.emplace_back(*x_);
    }
    return;
  }
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    _x->template collect_where<T, U>(results_, f);
    return true;
  });
}
template <typename T, typename U>
POLYREGION_EXPORT std::vector<U>
polyregion::polyast::PassPhase::Any::collect_where(const std::function<std::optional<U>(const T &)> &f) const {
  std::vector<U> results_;
  collect_where<T, U>(results_, f);
  return results_;
}
template <typename T> POLYREGION_EXPORT std::vector<T> polyregion::polyast::PassPhase::Any::collect_all() const {
  return collect_where<T, T>([](auto &x) { return std::optional<T>{x}; });
}
template <typename T>
POLYREGION_EXPORT polyregion::polyast::PassPhase::Any
polyregion::polyast::PassPhase::Any::modify_all(const std::function<T(const T &)> &f) const {
  if constexpr (std::is_same_v<T, polyregion::polyast::PassPhase::Any>) {
    return f(*this);
  }
  std::optional<polyregion::polyast::PassPhase::Any> result_;
  All::applyOr([&, id = _v->id()]<typename V>() -> bool {
    if (V::variant_id != id) return false;
    auto _x = std::static_pointer_cast<V>(_v);
    result_ = _x->template modify_all<T>(f).widen();
    return true;
  });
  if (!result_) {
    std::abort();
  }
  return *result_;
}
namespace std {

template <typename T> struct hash<std::vector<T>> {
  std::size_t operator()(std::vector<T> const &xs) const noexcept {
    std::size_t seed = xs.size();
    for (auto &x : xs) {
      seed ^= std::hash<T>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
    }
    return seed;
  }
};

template <typename T> struct hash<std::set<T>> {
  std::size_t operator()(std::set<T> const &xs) const noexcept {
    std::size_t seed = xs.size();
    for (auto &x : xs) {
      seed ^= std::hash<T>()(x) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
    }
    return seed;
  }
};

template <> struct hash<polyregion::polyast::Sym> {
  std::size_t operator()(const polyregion::polyast::Sym &) const noexcept;
};
template <> struct hash<polyregion::polyast::SourcePosition> {
  std::size_t operator()(const polyregion::polyast::SourcePosition &) const noexcept;
};
template <> struct hash<polyregion::polyast::Origin> {
  std::size_t operator()(const polyregion::polyast::Origin &) const noexcept;
};
template <> struct hash<polyregion::polyast::Named> {
  std::size_t operator()(const polyregion::polyast::Named &) const noexcept;
};
template <> struct hash<polyregion::polyast::TypeKind::Any> {
  std::size_t operator()(const polyregion::polyast::TypeKind::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::TypeKind::None> {
  std::size_t operator()(const polyregion::polyast::TypeKind::None &) const noexcept;
};
template <> struct hash<polyregion::polyast::TypeKind::Ref> {
  std::size_t operator()(const polyregion::polyast::TypeKind::Ref &) const noexcept;
};
template <> struct hash<polyregion::polyast::TypeKind::Integral> {
  std::size_t operator()(const polyregion::polyast::TypeKind::Integral &) const noexcept;
};
template <> struct hash<polyregion::polyast::TypeKind::Fractional> {
  std::size_t operator()(const polyregion::polyast::TypeKind::Fractional &) const noexcept;
};
template <> struct hash<polyregion::polyast::TypeSpace::Any> {
  std::size_t operator()(const polyregion::polyast::TypeSpace::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::TypeSpace::Global> {
  std::size_t operator()(const polyregion::polyast::TypeSpace::Global &) const noexcept;
};
template <> struct hash<polyregion::polyast::TypeSpace::Local> {
  std::size_t operator()(const polyregion::polyast::TypeSpace::Local &) const noexcept;
};
template <> struct hash<polyregion::polyast::TypeSpace::Private> {
  std::size_t operator()(const polyregion::polyast::TypeSpace::Private &) const noexcept;
};
template <> struct hash<polyregion::polyast::TypeSpace::Constant> {
  std::size_t operator()(const polyregion::polyast::TypeSpace::Constant &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::Any> {
  std::size_t operator()(const polyregion::polyast::Type::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::Float16> {
  std::size_t operator()(const polyregion::polyast::Type::Float16 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::Float32> {
  std::size_t operator()(const polyregion::polyast::Type::Float32 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::Float64> {
  std::size_t operator()(const polyregion::polyast::Type::Float64 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::IntU8> {
  std::size_t operator()(const polyregion::polyast::Type::IntU8 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::IntU16> {
  std::size_t operator()(const polyregion::polyast::Type::IntU16 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::IntU32> {
  std::size_t operator()(const polyregion::polyast::Type::IntU32 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::IntU64> {
  std::size_t operator()(const polyregion::polyast::Type::IntU64 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::IntS8> {
  std::size_t operator()(const polyregion::polyast::Type::IntS8 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::IntS16> {
  std::size_t operator()(const polyregion::polyast::Type::IntS16 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::IntS32> {
  std::size_t operator()(const polyregion::polyast::Type::IntS32 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::IntS64> {
  std::size_t operator()(const polyregion::polyast::Type::IntS64 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::Nothing> {
  std::size_t operator()(const polyregion::polyast::Type::Nothing &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::Unit0> {
  std::size_t operator()(const polyregion::polyast::Type::Unit0 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::Bool1> {
  std::size_t operator()(const polyregion::polyast::Type::Bool1 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::Struct> {
  std::size_t operator()(const polyregion::polyast::Type::Struct &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::Ptr> {
  std::size_t operator()(const polyregion::polyast::Type::Ptr &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::Arr> {
  std::size_t operator()(const polyregion::polyast::Type::Arr &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::Var> {
  std::size_t operator()(const polyregion::polyast::Type::Var &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::Exec> {
  std::size_t operator()(const polyregion::polyast::Type::Exec &) const noexcept;
};
template <> struct hash<polyregion::polyast::Type::FnRef> {
  std::size_t operator()(const polyregion::polyast::Type::FnRef &) const noexcept;
};
template <> struct hash<polyregion::polyast::PathStep::Any> {
  std::size_t operator()(const polyregion::polyast::PathStep::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::PathStep::Field> {
  std::size_t operator()(const polyregion::polyast::PathStep::Field &) const noexcept;
};
template <> struct hash<polyregion::polyast::PathStep::Deref> {
  std::size_t operator()(const polyregion::polyast::PathStep::Deref &) const noexcept;
};
template <> struct hash<polyregion::polyast::PathStep::Index> {
  std::size_t operator()(const polyregion::polyast::PathStep::Index &) const noexcept;
};
template <> struct hash<polyregion::polyast::PathStep::IndexDyn> {
  std::size_t operator()(const polyregion::polyast::PathStep::IndexDyn &) const noexcept;
};
template <> struct hash<polyregion::polyast::Region::Any> {
  std::size_t operator()(const polyregion::polyast::Region::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::Region::Rooted> {
  std::size_t operator()(const polyregion::polyast::Region::Rooted &) const noexcept;
};
template <> struct hash<polyregion::polyast::Region::Opaque> {
  std::size_t operator()(const polyregion::polyast::Region::Opaque &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::Any> {
  std::size_t operator()(const polyregion::polyast::Term::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::Float16Const> {
  std::size_t operator()(const polyregion::polyast::Term::Float16Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::Float32Const> {
  std::size_t operator()(const polyregion::polyast::Term::Float32Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::Float64Const> {
  std::size_t operator()(const polyregion::polyast::Term::Float64Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::IntU8Const> {
  std::size_t operator()(const polyregion::polyast::Term::IntU8Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::IntU16Const> {
  std::size_t operator()(const polyregion::polyast::Term::IntU16Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::IntU32Const> {
  std::size_t operator()(const polyregion::polyast::Term::IntU32Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::IntU64Const> {
  std::size_t operator()(const polyregion::polyast::Term::IntU64Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::IntS8Const> {
  std::size_t operator()(const polyregion::polyast::Term::IntS8Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::IntS16Const> {
  std::size_t operator()(const polyregion::polyast::Term::IntS16Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::IntS32Const> {
  std::size_t operator()(const polyregion::polyast::Term::IntS32Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::IntS64Const> {
  std::size_t operator()(const polyregion::polyast::Term::IntS64Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::Unit0Const> {
  std::size_t operator()(const polyregion::polyast::Term::Unit0Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::Bool1Const> {
  std::size_t operator()(const polyregion::polyast::Term::Bool1Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::NullPtrConst> {
  std::size_t operator()(const polyregion::polyast::Term::NullPtrConst &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::StringConst> {
  std::size_t operator()(const polyregion::polyast::Term::StringConst &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::Poison> {
  std::size_t operator()(const polyregion::polyast::Term::Poison &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::Defer> {
  std::size_t operator()(const polyregion::polyast::Term::Defer &) const noexcept;
};
template <> struct hash<polyregion::polyast::Term::Select> {
  std::size_t operator()(const polyregion::polyast::Term::Select &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::Any> {
  std::size_t operator()(const polyregion::polyast::Expr::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::Alias> {
  std::size_t operator()(const polyregion::polyast::Expr::Alias &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::SpecOp> {
  std::size_t operator()(const polyregion::polyast::Expr::SpecOp &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::MathOp> {
  std::size_t operator()(const polyregion::polyast::Expr::MathOp &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::IntrOp> {
  std::size_t operator()(const polyregion::polyast::Expr::IntrOp &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::Cast> {
  std::size_t operator()(const polyregion::polyast::Expr::Cast &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::BitCast> {
  std::size_t operator()(const polyregion::polyast::Expr::BitCast &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::Index> {
  std::size_t operator()(const polyregion::polyast::Expr::Index &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::RefTo> {
  std::size_t operator()(const polyregion::polyast::Expr::RefTo &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::Alloc> {
  std::size_t operator()(const polyregion::polyast::Expr::Alloc &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::Invoke> {
  std::size_t operator()(const polyregion::polyast::Expr::Invoke &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::ForeignCall> {
  std::size_t operator()(const polyregion::polyast::Expr::ForeignCall &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::OffsetOf> {
  std::size_t operator()(const polyregion::polyast::Expr::OffsetOf &) const noexcept;
};
template <> struct hash<polyregion::polyast::Expr::SizeOf> {
  std::size_t operator()(const polyregion::polyast::Expr::SizeOf &) const noexcept;
};
template <> struct hash<polyregion::polyast::Overload> {
  std::size_t operator()(const polyregion::polyast::Overload &) const noexcept;
};
template <> struct hash<polyregion::polyast::AtomicOp::Any> {
  std::size_t operator()(const polyregion::polyast::AtomicOp::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::AtomicOp::Xchg> {
  std::size_t operator()(const polyregion::polyast::AtomicOp::Xchg &) const noexcept;
};
template <> struct hash<polyregion::polyast::AtomicOp::Add> {
  std::size_t operator()(const polyregion::polyast::AtomicOp::Add &) const noexcept;
};
template <> struct hash<polyregion::polyast::AtomicOp::Sub> {
  std::size_t operator()(const polyregion::polyast::AtomicOp::Sub &) const noexcept;
};
template <> struct hash<polyregion::polyast::AtomicOp::And> {
  std::size_t operator()(const polyregion::polyast::AtomicOp::And &) const noexcept;
};
template <> struct hash<polyregion::polyast::AtomicOp::Or> {
  std::size_t operator()(const polyregion::polyast::AtomicOp::Or &) const noexcept;
};
template <> struct hash<polyregion::polyast::AtomicOp::Xor> {
  std::size_t operator()(const polyregion::polyast::AtomicOp::Xor &) const noexcept;
};
template <> struct hash<polyregion::polyast::AtomicOp::Min> {
  std::size_t operator()(const polyregion::polyast::AtomicOp::Min &) const noexcept;
};
template <> struct hash<polyregion::polyast::AtomicOp::Max> {
  std::size_t operator()(const polyregion::polyast::AtomicOp::Max &) const noexcept;
};
template <> struct hash<polyregion::polyast::MemScope::Any> {
  std::size_t operator()(const polyregion::polyast::MemScope::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::MemScope::Subgroup> {
  std::size_t operator()(const polyregion::polyast::MemScope::Subgroup &) const noexcept;
};
template <> struct hash<polyregion::polyast::MemScope::Workgroup> {
  std::size_t operator()(const polyregion::polyast::MemScope::Workgroup &) const noexcept;
};
template <> struct hash<polyregion::polyast::MemScope::Device> {
  std::size_t operator()(const polyregion::polyast::MemScope::Device &) const noexcept;
};
template <> struct hash<polyregion::polyast::MemScope::System> {
  std::size_t operator()(const polyregion::polyast::MemScope::System &) const noexcept;
};
template <> struct hash<polyregion::polyast::MemOrder::Any> {
  std::size_t operator()(const polyregion::polyast::MemOrder::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::MemOrder::Relaxed> {
  std::size_t operator()(const polyregion::polyast::MemOrder::Relaxed &) const noexcept;
};
template <> struct hash<polyregion::polyast::MemOrder::Acquire> {
  std::size_t operator()(const polyregion::polyast::MemOrder::Acquire &) const noexcept;
};
template <> struct hash<polyregion::polyast::MemOrder::Release> {
  std::size_t operator()(const polyregion::polyast::MemOrder::Release &) const noexcept;
};
template <> struct hash<polyregion::polyast::MemOrder::AcqRel> {
  std::size_t operator()(const polyregion::polyast::MemOrder::AcqRel &) const noexcept;
};
template <> struct hash<polyregion::polyast::MemOrder::SeqCst> {
  std::size_t operator()(const polyregion::polyast::MemOrder::SeqCst &) const noexcept;
};
template <> struct hash<polyregion::polyast::Direction::Any> {
  std::size_t operator()(const polyregion::polyast::Direction::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::Direction::LocalToRemote> {
  std::size_t operator()(const polyregion::polyast::Direction::LocalToRemote &) const noexcept;
};
template <> struct hash<polyregion::polyast::Direction::RemoteToLocal> {
  std::size_t operator()(const polyregion::polyast::Direction::RemoteToLocal &) const noexcept;
};
template <> struct hash<polyregion::polyast::Direction::RemoteToRemote> {
  std::size_t operator()(const polyregion::polyast::Direction::RemoteToRemote &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::Any> {
  std::size_t operator()(const polyregion::polyast::Spec::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::Assert> {
  std::size_t operator()(const polyregion::polyast::Spec::Assert &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuBarrierGlobal> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuBarrierGlobal &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuBarrierLocal> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuBarrierLocal &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuBarrierAll> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuBarrierAll &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuFenceGlobal> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuFenceGlobal &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuFenceLocal> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuFenceLocal &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuFenceAll> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuFenceAll &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuGlobalIdx> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuGlobalIdx &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuGlobalSize> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuGlobalSize &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuGroupIdx> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuGroupIdx &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuGroupSize> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuGroupSize &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuLocalIdx> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuLocalIdx &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuLocalSize> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuLocalSize &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuLaneIdx> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuLaneIdx &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuSubgroupSize> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuSubgroupSize &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuShuffleDown> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuShuffleDown &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuShuffleUp> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuShuffleUp &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuShuffleIdx> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuShuffleIdx &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuShuffleXor> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuShuffleXor &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuSubgroupBarrier> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuSubgroupBarrier &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuBallot> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuBallot &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuVoteAny> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuVoteAny &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuVoteAll> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuVoteAll &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuAtomicRMW> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuAtomicRMW &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuAtomicCAS> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuAtomicCAS &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuGroupReduce> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuGroupReduce &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuGroupInclusiveScan> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuGroupInclusiveScan &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuGroupExclusiveScan> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuGroupExclusiveScan &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuVolatileLoad> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuVolatileLoad &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::GpuVolatileStore> {
  std::size_t operator()(const polyregion::polyast::Spec::GpuVolatileStore &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::RemoteLaunch> {
  std::size_t operator()(const polyregion::polyast::Spec::RemoteLaunch &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::RemoteAlloc> {
  std::size_t operator()(const polyregion::polyast::Spec::RemoteAlloc &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::RemoteTempAlloc> {
  std::size_t operator()(const polyregion::polyast::Spec::RemoteTempAlloc &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::RemoteFree> {
  std::size_t operator()(const polyregion::polyast::Spec::RemoteFree &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::RemoteMemcpy> {
  std::size_t operator()(const polyregion::polyast::Spec::RemoteMemcpy &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::RemoteSync> {
  std::size_t operator()(const polyregion::polyast::Spec::RemoteSync &) const noexcept;
};
template <> struct hash<polyregion::polyast::Spec::RemoteExtent> {
  std::size_t operator()(const polyregion::polyast::Spec::RemoteExtent &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::Any> {
  std::size_t operator()(const polyregion::polyast::Intr::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::BNot> {
  std::size_t operator()(const polyregion::polyast::Intr::BNot &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::LogicNot> {
  std::size_t operator()(const polyregion::polyast::Intr::LogicNot &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::Pos> {
  std::size_t operator()(const polyregion::polyast::Intr::Pos &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::Neg> {
  std::size_t operator()(const polyregion::polyast::Intr::Neg &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::Add> {
  std::size_t operator()(const polyregion::polyast::Intr::Add &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::Sub> {
  std::size_t operator()(const polyregion::polyast::Intr::Sub &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::Mul> {
  std::size_t operator()(const polyregion::polyast::Intr::Mul &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::Div> {
  std::size_t operator()(const polyregion::polyast::Intr::Div &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::Rem> {
  std::size_t operator()(const polyregion::polyast::Intr::Rem &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::Min> {
  std::size_t operator()(const polyregion::polyast::Intr::Min &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::Max> {
  std::size_t operator()(const polyregion::polyast::Intr::Max &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::BAnd> {
  std::size_t operator()(const polyregion::polyast::Intr::BAnd &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::BOr> {
  std::size_t operator()(const polyregion::polyast::Intr::BOr &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::BXor> {
  std::size_t operator()(const polyregion::polyast::Intr::BXor &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::BSL> {
  std::size_t operator()(const polyregion::polyast::Intr::BSL &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::BSR> {
  std::size_t operator()(const polyregion::polyast::Intr::BSR &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::BZSR> {
  std::size_t operator()(const polyregion::polyast::Intr::BZSR &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::PopCount> {
  std::size_t operator()(const polyregion::polyast::Intr::PopCount &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::LogicAnd> {
  std::size_t operator()(const polyregion::polyast::Intr::LogicAnd &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::LogicOr> {
  std::size_t operator()(const polyregion::polyast::Intr::LogicOr &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::LogicEq> {
  std::size_t operator()(const polyregion::polyast::Intr::LogicEq &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::LogicNeq> {
  std::size_t operator()(const polyregion::polyast::Intr::LogicNeq &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::LogicLte> {
  std::size_t operator()(const polyregion::polyast::Intr::LogicLte &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::LogicGte> {
  std::size_t operator()(const polyregion::polyast::Intr::LogicGte &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::LogicLt> {
  std::size_t operator()(const polyregion::polyast::Intr::LogicLt &) const noexcept;
};
template <> struct hash<polyregion::polyast::Intr::LogicGt> {
  std::size_t operator()(const polyregion::polyast::Intr::LogicGt &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Any> {
  std::size_t operator()(const polyregion::polyast::Math::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Abs> {
  std::size_t operator()(const polyregion::polyast::Math::Abs &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Sin> {
  std::size_t operator()(const polyregion::polyast::Math::Sin &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Cos> {
  std::size_t operator()(const polyregion::polyast::Math::Cos &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Tan> {
  std::size_t operator()(const polyregion::polyast::Math::Tan &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Asin> {
  std::size_t operator()(const polyregion::polyast::Math::Asin &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Acos> {
  std::size_t operator()(const polyregion::polyast::Math::Acos &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Atan> {
  std::size_t operator()(const polyregion::polyast::Math::Atan &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Sinh> {
  std::size_t operator()(const polyregion::polyast::Math::Sinh &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Cosh> {
  std::size_t operator()(const polyregion::polyast::Math::Cosh &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Tanh> {
  std::size_t operator()(const polyregion::polyast::Math::Tanh &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Signum> {
  std::size_t operator()(const polyregion::polyast::Math::Signum &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Round> {
  std::size_t operator()(const polyregion::polyast::Math::Round &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Ceil> {
  std::size_t operator()(const polyregion::polyast::Math::Ceil &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Floor> {
  std::size_t operator()(const polyregion::polyast::Math::Floor &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Rint> {
  std::size_t operator()(const polyregion::polyast::Math::Rint &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Sqrt> {
  std::size_t operator()(const polyregion::polyast::Math::Sqrt &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Cbrt> {
  std::size_t operator()(const polyregion::polyast::Math::Cbrt &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Exp> {
  std::size_t operator()(const polyregion::polyast::Math::Exp &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Expm1> {
  std::size_t operator()(const polyregion::polyast::Math::Expm1 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Log> {
  std::size_t operator()(const polyregion::polyast::Math::Log &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Log1p> {
  std::size_t operator()(const polyregion::polyast::Math::Log1p &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Log10> {
  std::size_t operator()(const polyregion::polyast::Math::Log10 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Pow> {
  std::size_t operator()(const polyregion::polyast::Math::Pow &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Atan2> {
  std::size_t operator()(const polyregion::polyast::Math::Atan2 &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Hypot> {
  std::size_t operator()(const polyregion::polyast::Math::Hypot &) const noexcept;
};
template <> struct hash<polyregion::polyast::Math::Fma> {
  std::size_t operator()(const polyregion::polyast::Math::Fma &) const noexcept;
};
template <> struct hash<polyregion::polyast::ExceptionKind> {
  std::size_t operator()(const polyregion::polyast::ExceptionKind &) const noexcept;
};
template <> struct hash<polyregion::polyast::Handler> {
  std::size_t operator()(const polyregion::polyast::Handler &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::Any> {
  std::size_t operator()(const polyregion::polyast::Stmt::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::Var> {
  std::size_t operator()(const polyregion::polyast::Stmt::Var &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::Mut> {
  std::size_t operator()(const polyregion::polyast::Stmt::Mut &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::Update> {
  std::size_t operator()(const polyregion::polyast::Stmt::Update &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::While> {
  std::size_t operator()(const polyregion::polyast::Stmt::While &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::ForRange> {
  std::size_t operator()(const polyregion::polyast::Stmt::ForRange &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::Break> {
  std::size_t operator()(const polyregion::polyast::Stmt::Break &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::Cont> {
  std::size_t operator()(const polyregion::polyast::Stmt::Cont &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::Cond> {
  std::size_t operator()(const polyregion::polyast::Stmt::Cond &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::Return> {
  std::size_t operator()(const polyregion::polyast::Stmt::Return &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::Annotated> {
  std::size_t operator()(const polyregion::polyast::Stmt::Annotated &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::Try> {
  std::size_t operator()(const polyregion::polyast::Stmt::Try &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::Raise> {
  std::size_t operator()(const polyregion::polyast::Stmt::Raise &) const noexcept;
};
template <> struct hash<polyregion::polyast::Stmt::Rethrow> {
  std::size_t operator()(const polyregion::polyast::Stmt::Rethrow &) const noexcept;
};
template <> struct hash<polyregion::polyast::Signature> {
  std::size_t operator()(const polyregion::polyast::Signature &) const noexcept;
};
template <> struct hash<polyregion::polyast::FunctionVisibility::Any> {
  std::size_t operator()(const polyregion::polyast::FunctionVisibility::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::FunctionVisibility::Internal> {
  std::size_t operator()(const polyregion::polyast::FunctionVisibility::Internal &) const noexcept;
};
template <> struct hash<polyregion::polyast::FunctionVisibility::Exported> {
  std::size_t operator()(const polyregion::polyast::FunctionVisibility::Exported &) const noexcept;
};
template <> struct hash<polyregion::polyast::FunctionFpMode::Any> {
  std::size_t operator()(const polyregion::polyast::FunctionFpMode::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::FunctionFpMode::Relaxed> {
  std::size_t operator()(const polyregion::polyast::FunctionFpMode::Relaxed &) const noexcept;
};
template <> struct hash<polyregion::polyast::FunctionFpMode::Strict> {
  std::size_t operator()(const polyregion::polyast::FunctionFpMode::Strict &) const noexcept;
};
template <> struct hash<polyregion::polyast::FunctionAffinity::Any> {
  std::size_t operator()(const polyregion::polyast::FunctionAffinity::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::FunctionAffinity::Offload> {
  std::size_t operator()(const polyregion::polyast::FunctionAffinity::Offload &) const noexcept;
};
template <> struct hash<polyregion::polyast::FunctionAffinity::Host> {
  std::size_t operator()(const polyregion::polyast::FunctionAffinity::Host &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgAccess::Any> {
  std::size_t operator()(const polyregion::polyast::ArgAccess::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgAccess::Read> {
  std::size_t operator()(const polyregion::polyast::ArgAccess::Read &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgAccess::Write> {
  std::size_t operator()(const polyregion::polyast::ArgAccess::Write &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgAccess::ReadWrite> {
  std::size_t operator()(const polyregion::polyast::ArgAccess::ReadWrite &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgSizeExpr::Any> {
  std::size_t operator()(const polyregion::polyast::ArgSizeExpr::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgSizeExpr::Param> {
  std::size_t operator()(const polyregion::polyast::ArgSizeExpr::Param &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgSizeExpr::Const> {
  std::size_t operator()(const polyregion::polyast::ArgSizeExpr::Const &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgSizeExpr::Add> {
  std::size_t operator()(const polyregion::polyast::ArgSizeExpr::Add &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgSizeExpr::Mul> {
  std::size_t operator()(const polyregion::polyast::ArgSizeExpr::Mul &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgSizeExpr::Min> {
  std::size_t operator()(const polyregion::polyast::ArgSizeExpr::Min &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgSizeExpr::Result> {
  std::size_t operator()(const polyregion::polyast::ArgSizeExpr::Result &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgExtent::Any> {
  std::size_t operator()(const polyregion::polyast::ArgExtent::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgExtent::Elements> {
  std::size_t operator()(const polyregion::polyast::ArgExtent::Elements &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgExtent::Bytes> {
  std::size_t operator()(const polyregion::polyast::ArgExtent::Bytes &) const noexcept;
};
template <> struct hash<polyregion::polyast::ArgBoundary> {
  std::size_t operator()(const polyregion::polyast::ArgBoundary &) const noexcept;
};
template <> struct hash<polyregion::polyast::Arg> {
  std::size_t operator()(const polyregion::polyast::Arg &) const noexcept;
};
template <> struct hash<polyregion::polyast::FunctionDecl> {
  std::size_t operator()(const polyregion::polyast::FunctionDecl &) const noexcept;
};
template <> struct hash<polyregion::polyast::CallConvention::Any> {
  std::size_t operator()(const polyregion::polyast::CallConvention::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::CallConvention::RegularCall> {
  std::size_t operator()(const polyregion::polyast::CallConvention::RegularCall &) const noexcept;
};
template <> struct hash<polyregion::polyast::CallConvention::OffloadEntry> {
  std::size_t operator()(const polyregion::polyast::CallConvention::OffloadEntry &) const noexcept;
};
template <> struct hash<polyregion::polyast::Function> {
  std::size_t operator()(const polyregion::polyast::Function &) const noexcept;
};
template <> struct hash<polyregion::polyast::UnionTagTest::Any> {
  std::size_t operator()(const polyregion::polyast::UnionTagTest::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::UnionTagTest::Eq> {
  std::size_t operator()(const polyregion::polyast::UnionTagTest::Eq &) const noexcept;
};
template <> struct hash<polyregion::polyast::UnionTagTest::Ne> {
  std::size_t operator()(const polyregion::polyast::UnionTagTest::Ne &) const noexcept;
};
template <> struct hash<polyregion::polyast::UnionTagTest::Lt> {
  std::size_t operator()(const polyregion::polyast::UnionTagTest::Lt &) const noexcept;
};
template <> struct hash<polyregion::polyast::UnionTagTest::Ge> {
  std::size_t operator()(const polyregion::polyast::UnionTagTest::Ge &) const noexcept;
};
template <> struct hash<polyregion::polyast::UnionTag> {
  std::size_t operator()(const polyregion::polyast::UnionTag &) const noexcept;
};
template <> struct hash<polyregion::polyast::StructDef> {
  std::size_t operator()(const polyregion::polyast::StructDef &) const noexcept;
};
template <> struct hash<polyregion::polyast::Mirror> {
  std::size_t operator()(const polyregion::polyast::Mirror &) const noexcept;
};
template <> struct hash<polyregion::polyast::PassPhase::Any> {
  std::size_t operator()(const polyregion::polyast::PassPhase::Any &) const noexcept;
};
template <> struct hash<polyregion::polyast::PassPhase::Initial> {
  std::size_t operator()(const polyregion::polyast::PassPhase::Initial &) const noexcept;
};
template <> struct hash<polyregion::polyast::PassPhase::PostMono> {
  std::size_t operator()(const polyregion::polyast::PassPhase::PostMono &) const noexcept;
};
template <> struct hash<polyregion::polyast::MetaEntry> {
  std::size_t operator()(const polyregion::polyast::MetaEntry &) const noexcept;
};
template <> struct hash<polyregion::polyast::Program> {
  std::size_t operator()(const polyregion::polyast::Program &) const noexcept;
};
template <> struct hash<polyregion::polyast::StructLayoutMember> {
  std::size_t operator()(const polyregion::polyast::StructLayoutMember &) const noexcept;
};
template <> struct hash<polyregion::polyast::StructLayout> {
  std::size_t operator()(const polyregion::polyast::StructLayout &) const noexcept;
};
template <> struct hash<polyregion::polyast::CompileEvent> {
  std::size_t operator()(const polyregion::polyast::CompileEvent &) const noexcept;
};
template <> struct hash<polyregion::polyast::PassArg> {
  std::size_t operator()(const polyregion::polyast::PassArg &) const noexcept;
};
template <> struct hash<polyregion::polyast::PassSpec> {
  std::size_t operator()(const polyregion::polyast::PassSpec &) const noexcept;
};
template <> struct hash<polyregion::polyast::PassPipeline> {
  std::size_t operator()(const polyregion::polyast::PassPipeline &) const noexcept;
};
template <> struct hash<polyregion::polyast::PassRunResult> {
  std::size_t operator()(const polyregion::polyast::PassRunResult &) const noexcept;
};
template <> struct hash<polyregion::polyast::CompileResult> {
  std::size_t operator()(const polyregion::polyast::CompileResult &) const noexcept;
};
template <> struct hash<polyregion::polyast::Interface> {
  std::size_t operator()(const polyregion::polyast::Interface &) const noexcept;
};
template <> struct hash<polyregion::polyast::Package> {
  std::size_t operator()(const polyregion::polyast::Package &) const noexcept;
};
template <> struct hash<polyregion::polyast::ProgramTypeSize> {
  std::size_t operator()(const polyregion::polyast::ProgramTypeSize &) const noexcept;
};
template <> struct hash<polyregion::polyast::ProgramLinkRequest> {
  std::size_t operator()(const polyregion::polyast::ProgramLinkRequest &) const noexcept;
};
template <> struct hash<polyregion::polyast::PackageFragment> {
  std::size_t operator()(const polyregion::polyast::PackageFragment &) const noexcept;
};
template <> struct hash<polyregion::polyast::PackageLinkRequest> {
  std::size_t operator()(const polyregion::polyast::PackageLinkRequest &) const noexcept;
};
template <> struct hash<polyregion::polyast::CompileModule> {
  std::size_t operator()(const polyregion::polyast::CompileModule &) const noexcept;
};
template <> struct hash<polyregion::polyast::CompileRoot> {
  std::size_t operator()(const polyregion::polyast::CompileRoot &) const noexcept;
};
template <> struct hash<polyregion::polyast::CompileBundle> {
  std::size_t operator()(const polyregion::polyast::CompileBundle &) const noexcept;
};

} // namespace std

#ifndef _MSC_VER
  #pragma clang diagnostic pop // -Wunknown-pragmas
#endif
