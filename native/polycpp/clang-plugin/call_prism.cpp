#include <string_view>

#include "clang/AST/Expr.h"

#include "aspartame/all.hpp"

#include "call_prism_internal.hpp"
#include "clang_utils.h"

namespace polyregion::polystl {

using namespace aspartame;

namespace call_prism {

namespace {
struct PrismGroup {
  std::string_view name;
  Vector<CallPrism> prisms;
};
} // namespace

Vector<Term::Any> lowerArguments(const clang::CallExpr &call, Remapper &self, Remapper::RemapContext &r) {
  return call.arguments() | map([&](const auto *arg) { return r.newVar(self.handleExpr(arg, r)); }) | to_vector();
}

Expr::Any unitAfterArguments(const clang::CallExpr &call, Remapper &self, Remapper::RemapContext &r) {
  (void)lowerArguments(call, self, r);
  return Expr::Alias(Term::Unit0Const());
}

Opt<MatchedCall> errorStatePrism(const clang::CallExpr &call, const clang::FunctionDecl &decl, const std::string_view peek,
                                 const std::string_view get) {
  const auto name = decl.getQualifiedNameAsString();
  if (call.getNumArgs() != 0 || (name != peek && name != get)) return {};
  const auto *expression = &call;
  return MatchedCall{.lower = Lowering{[expression](Remapper &self, Remapper::RemapContext &r) -> Expr::Any {
                       (void)lowerArguments(*expression, self, r);
                       return Remapper::integralConstOfType(self.handleType(expression->getType(), r), 0);
                     }},
                     .preservesExceptionMetadata = false};
}

Opt<MatchedCall> ignoredCallPrism(const clang::CallExpr &call, const clang::FunctionDecl &decl, const std::string_view errorName,
                                  const bool sink) {
  const bool error = decl.getQualifiedNameAsString() == errorName && call.getNumArgs() >= 1;
  if (!error && !sink) return {};
  const auto *expression = &call;
  return MatchedCall{
      .lower = Lowering{[expression](Remapper &self, Remapper::RemapContext &r) { return unitAfterArguments(*expression, self, r); }},
      .preservesExceptionMetadata = false};
}

Term::Any packageContext() {
  const auto type = Type::Ptr(Type::IntU8(), TypeSpace::Global()).widen();
  return Term::Select(Named("#context", type), {}, type);
}

Term::Select termToSelect(const Term::Any &term, Remapper::RemapContext &r) {
  if (const auto selected = term.get<Term::Select>()) return *selected;
  const auto name = r.newName(term.tpe());
  r.push(Stmt::Var(name, Expr::Alias(term), false));
  return Term::Select(name, {}, term.tpe());
}

Expr::Any referenceTerm(const Term::Any &term, Remapper::RemapContext &r) {
  if (term.tpe().is<Type::Ptr>()) return Expr::Alias(term);
  const auto selected = termToSelect(term, r);
  const auto space = selected.root.tpe.get<Type::Ptr>()
                     ^ fold([](const auto &pointer) { return pointer.space; }, [] { return TypeSpace::Private().widen(); });
  return Expr::RefTo(selected, {}, term.tpe(), space, Region::Opaque());
}

Vector<Type::Any> functionTypeArguments(const FunctionDecl &decl) {
  return decl.tpeVars | map([](const auto &variable) { return variable.widen(); }) | to_vector();
}

Opt<MatchedCall> remoteRuntimePrism(const clang::CallExpr &call, const clang::FunctionDecl &decl, const std::string_view prefix) {
  const auto name = decl.getQualifiedNameAsString();
  const auto api = [&](const std::string_view suffix) { return name == std::string(prefix) + std::string(suffix); };
  const bool allocate = api("Malloc") && call.getNumArgs() == 2;
  const bool release = api("Free") && call.getNumArgs() == 1;
  const bool asyncCopy = (api("MemcpyAsync") || (prefix == "hip" && api("MemcpyWithStream"))) && call.getNumArgs() == 5;
  const bool copy = (api("Memcpy") && call.getNumArgs() == 4) || asyncCopy;
  const bool asyncFill = api("MemsetAsync") && call.getNumArgs() == 4;
  const bool fill = (api("Memset") && call.getNumArgs() == 3) || asyncFill;
  if (!allocate && !release && !copy && !fill) return {};
  const auto *expression = &call;
  return MatchedCall{
      .lower = Lowering{[expression, allocate, release, copy, asyncCopy, asyncFill](Remapper &self,
                                                                                    Remapper::RemapContext &r) -> Expr::Any {
        const auto result = [&] { return Remapper::integralConstOfType(self.handleType(expression->getType(), r), 0); };
        const auto arguments = lowerArguments(*expression, self, r);
        if ((asyncCopy || asyncFill)
            && !expression->getArg(expression->getNumArgs() - 1)
                    ->isNullPointerConstant(self.context, clang::Expr::NPC_ValueDependentIsNotNull))
          raise(fmt::format("Non-default CUDA/HIP streams are not supported in package code at {}",
                            expression->getArg(expression->getNumArgs() - 1)->getExprLoc().printToString(self.context.getSourceManager())));
        if (allocate) {
          const auto bytes = r.newVar(Remapper::conform(r, Expr::Alias(arguments[1]), Type::IntU64()));
          const auto allocation = r.newVar(Expr::SpecOp(Spec::RemoteAlloc(packageContext(), bytes)));
          const auto target = arguments[0].tpe().get<Type::Ptr>();
          if (!target) raise("remote allocation output is not a pointer");
          const auto stored = r.newVar(Expr::Cast(allocation, target->comp));
          r.push(Stmt::Update(termToSelect(arguments[0], r), Term::IntU64Const(0), stored));
          return result();
        }
        if (release) {
          (void)r.newVar(Expr::SpecOp(Spec::RemoteFree(packageContext(), arguments[0])));
          return result();
        }
        if (copy) {
          clang::Expr::EvalResult evaluated;
          if (!expression->getArg(3)->EvaluateAsInt(evaluated, self.context) || !evaluated.Val.isInt())
            raise("remote copy direction is not constant");
          const auto direction = evaluated.Val.getInt().getLimitedValue();
          Direction::Any mapped = Direction::LocalToRemote();
          if (direction == 2) mapped = Direction::RemoteToLocal();
          else if (direction == 3) mapped = Direction::RemoteToRemote();
          else if (direction != 1) raise("unsupported remote copy direction");
          const auto destination = arguments[0];
          const auto source = arguments[1];
          const auto bytes = r.newVar(Remapper::conform(r, Expr::Alias(arguments[2]), Type::IntU64()));
          (void)r.newVar(Expr::SpecOp(Spec::RemoteMemcpy(packageContext(), destination, source, bytes, mapped)));
          return result();
        }
        const auto rawPointer = Type::Ptr(Type::IntU8(), TypeSpace::Global()).widen();
        const auto destination = r.newVar(Remapper::conform(r, Expr::Alias(arguments[0]), rawPointer));
        const auto value = r.newVar(Remapper::conform(r, Expr::Alias(arguments[1]), Type::IntS32()));
        const auto bytes = r.newVar(Remapper::conform(r, Expr::Alias(arguments[2]), Type::IntS64()));
        (void)r.newVar(Expr::ForeignCall("polyrt_device_memset", {packageContext(), destination, value, bytes}, Type::Unit0()));
        return result();
      }},
      .preservesExceptionMetadata = false};
}

static Opt<MatchedCall> match(const clang::CallExpr &call, const clang::FunctionDecl &decl, const clang::ASTContext &context) {
  // These are source API dialects, not output targets: the remapper creates one
  // target-neutral PolyAST program before backend fanout. Add oneDPL and future
  // CUDA/HIP source rewrites here rather than branching on the selected backend.
  const static Vector<PrismGroup> groups{{.name = "core", .prisms = corePrisms()},
                                         {.name = "polyregion", .prisms = polyregionPrisms()},
                                         {.name = "cuda", .prisms = cudaPrisms()},
                                         {.name = "hip", .prisms = hipPrisms()},
                                         {.name = "sycl", .prisms = syclPrisms()}};
  const static Vector<PrismGroup> fallbacks{{.name = "host-fallback", .prisms = coreFallbackPrisms()}};
  const auto matchAll = [&](const auto &candidates) {
    return candidates ^ flat_map([&](const auto &group) {
             return group.prisms ^ collect([&](const auto prism) -> Opt<std::pair<std::string_view, MatchedCall>> {
                      return prism(call, decl)
                             ^ map([&](const auto &matched) { return std::pair<std::string_view, MatchedCall>{group.name, matched}; });
                    });
           });
  };
  auto matches = matchAll(groups);
  // Attribute-based host sinks are intentionally lower priority than semantic
  // dialect matches (real vendor functions may themselves be [[noreturn]]).
  if (matches.empty()) matches = matchAll(fallbacks);
  if (matches.size() > 1) {
    const auto names = matches | map([](const auto &entry) { return std::string(entry.first); }) | mk_string(", ");
    raise("Multiple special-call prisms (" + names + ") matched " + pretty_string(&call, context));
  }
  return matches | head_maybe() | map([](auto &entry) { return std::move(entry.second); });
}

} // namespace call_prism

Opt<Expr::Any> Remapper::lowerSpecialCall(const clang::CallExpr &call, const clang::FunctionDecl &decl, RemapContext &r) {
  if (decl.getBuiltinID() == clang::Builtin::BI__builtin_launder || decl.getQualifiedNameAsString() == "std::launder") {
    if (call.getNumArgs() != 1) raise(fmt::format("{} expected one argument, got {}", decl.getQualifiedNameAsString(), call.getNumArgs()));
    // PolyAST has no stale-object identity to discard. Lower laundering at the call site so the argument's refined
    // pointer type and address space survive Clang's opaque builtin signature and the std::launder wrapper.
    return handleExpr(call.getArg(0)->IgnoreParenImpCasts(), r);
  }
  return call_prism::match(call, decl, context) ^ map([&](const auto &matched) { return matched.lower(*this, r); });
}

bool Remapper::specialCallPreservesExceptionMetadata(const clang::CallExpr &call, const clang::FunctionDecl &decl) const {
  return call_prism::match(call, decl, context) ^ exists([](const auto &matched) { return matched.preservesExceptionMetadata; });
}

} // namespace polyregion::polystl
