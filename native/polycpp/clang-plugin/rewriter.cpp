#include "rewriter.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "clang/AST/Attr.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/Mangle.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/StmtCXX.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/ASTMatchers/ASTMatchers.h"
#include "clang/Lex/MacroInfo.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Sema/Lookup.h"
#include "clang/Sema/Sema.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Casting.h"
#pragma GCC visibility push(default)
#include "llvm/Support/IOSandbox.h"
#pragma GCC visibility pop
#include "llvm/Support/MD5.h"
#include "llvm/Support/ThreadPool.h"

#include "aspartame/all.hpp"
#include "fmt/format.h"
#include "magic_enum/magic_enum.hpp"

#include "polyfront/diag.hpp"
#include "polyfront/image_manifest.hpp"
#include "polyfront/package.hpp"
#include "polyfront/package_program.hpp"
#include "polyfront/polyc_client.hpp"
#include "polyregion/conventions.h"
#include "polyregion/env.h"
#include "polyregion/env_keys.h"
#include "polyregion/program_import.hpp"

#include "ast.h"
#include "ast_visitors.h"
#include "clang_utils.h"
#include "codegen.h"
#include "remapper.h"

using namespace polyregion::polystl;
using namespace polyregion;
using polyregion::polyfront::emit;
using namespace polyregion::polyast;
using namespace polyregion::polyast::dsl;
using namespace aspartame;

namespace {

constexpr llvm::StringLiteral packageExportPrefix = "polyregion_export:";
constexpr llvm::StringLiteral packageExportTemplatePrefix = "polyregion_export_template:";
constexpr llvm::StringLiteral packageImplementsPrefix = "polyregion_implements:";
constexpr llvm::StringLiteral packageRequiresPrefix = "polyregion_requires:";
constexpr llvm::StringLiteral typeVariablePrefix = "polyregion_type_variable:";

std::optional<unsigned> packageTypeWidth(const clang::TemplateArgument &argument) {
  if (argument.getKind() != clang::TemplateArgument::Type) return {};
  const auto *record = argument.getAsType()->getAs<clang::RecordType>();
  if (!record) return {};
  for (const auto *attr : record->getDecl()->attrs()) {
    const auto *annotation = llvm::dyn_cast<clang::AnnotateAttr>(attr);
    if (!annotation) continue;
    const auto value = annotation->getAnnotation();
    if (!value.starts_with(typeVariablePrefix)) continue;
    constexpr llvm::StringLiteral marker = ":size=";
    const auto offset = value.find(marker);
    unsigned width = 0;
    if (offset == llvm::StringRef::npos || value.drop_front(offset + marker.size()).getAsInteger(10, width) || width == 0) return {};
    return width;
  }
  return {};
}

struct PackageExportMetadata {
  std::optional<Sym> name;
  std::optional<Sym> implements;
  Vector<std::string> requiredCapabilities;
  bool invalid;
};

PackageExportMetadata packageExportMetadata(const clang::FunctionDecl *decl, clang::DiagnosticsEngine &diag) {
  bool invalid = false;
  Vector<Sym> explicitNames;
  Vector<Sym> templateNames;
  Vector<Sym> implements;
  Vector<std::string> requiredCapabilities;
  for (const auto *attr : decl->attrs()) {
    const auto *annotation = llvm::dyn_cast<clang::AnnotateAttr>(attr);
    if (!annotation) continue;
    const auto value = annotation->getAnnotation();
    const auto parseSym = [&](const llvm::StringLiteral prefix, Vector<Sym> &out, const std::string_view kind) {
      if (!value.starts_with(prefix)) return false;
      const auto parts = value.drop_front(prefix.size()).str() ^ split('.');
      if (parts.empty() || parts ^ exists([](const auto &part) { return part.empty(); })) {
        emit(diag, annotation->getLocation(), clang::DiagnosticsEngine::Level::Error,
             POLYREGION_DIAG_POLYSTL "Malformed package %0 identity: %1", std::string(kind), value.str());
        invalid = true;
      } else out.emplace_back(parts);
      return true;
    };
    if (parseSym(packageExportPrefix, explicitNames, "export")) continue;
    if (parseSym(packageExportTemplatePrefix, templateNames, "export template")) continue;
    if (parseSym(packageImplementsPrefix, implements, "implementation")) continue;
    if (!value.starts_with(packageRequiresPrefix)) continue;
    const auto capability = value.drop_front(packageRequiresPrefix.size());
    if (capability.empty() || capability.contains('@')) {
      emit(diag, annotation->getLocation(), clang::DiagnosticsEngine::Level::Error,
           POLYREGION_DIAG_POLYSTL "Malformed package capability: %0", value.str());
      invalid = true;
    } else requiredCapabilities.emplace_back(capability.str());
  }

  const auto names = explicitNames | distinct() | to_vector();
  const auto templates = templateNames | distinct() | to_vector();
  const auto implementationNames = implements | distinct() | to_vector();
  if (names.size() > 1) {
    emit(diag, decl->getBeginLoc(), clang::DiagnosticsEngine::Level::Error,
         POLYREGION_DIAG_POLYSTL "Conflicting package export identities: %0",
         names | map([](const auto &name) { return fqcn(name); }) | mk_string(", "));
    invalid = true;
  }
  if (templates.size() > 1 || (!names.empty() && !templates.empty())) {
    emit(diag, decl->getBeginLoc(), clang::DiagnosticsEngine::Level::Error,
         POLYREGION_DIAG_POLYSTL "Conflicting package export identities on template: %0",
         templates | map([](const auto &name) { return fqcn(name); }) | mk_string(", "));
    invalid = true;
  }
  if (implementationNames.size() > 1) {
    emit(diag, decl->getBeginLoc(), clang::DiagnosticsEngine::Level::Error,
         POLYREGION_DIAG_POLYSTL "Conflicting package implementation identities: %0",
         implementationNames | map([](const auto &name) { return fqcn(name); }) | mk_string(", "));
    invalid = true;
  }
  const auto implementation = implementationNames.empty() ? std::optional<Sym>{} : std::optional<Sym>{implementationNames.front()};
  const auto capabilities = requiredCapabilities | distinct() | to_vector();
  if (invalid) return {.name = {}, .implements = {}, .requiredCapabilities = {}, .invalid = true};
  if (!names.empty()) return {.name = names.front(), .implements = implementation, .requiredCapabilities = capabilities, .invalid = false};
  if (!templates.empty()) {
    const auto *arguments = decl->getTemplateSpecializationArgs();
    if (!arguments) return {.name = {}, .implements = implementation, .requiredCapabilities = capabilities, .invalid = false};
    auto name = templates.front();
    bool foundWidth = false;
    for (const auto &argument : arguments->asArray())
      if (const auto width = packageTypeWidth(argument)) {
        name.fqn.back() += "_w" + std::to_string(*width);
        foundWidth = true;
      }
    if (!foundWidth) {
      emit(diag, decl->getBeginLoc(), clang::DiagnosticsEngine::Level::Error,
           POLYREGION_DIAG_POLYSTL "Package export template specialization has no sized type-variable argument: %0",
           decl->getQualifiedNameAsString());
      return {.name = {}, .implements = {}, .requiredCapabilities = {}, .invalid = true};
    }
    return {.name = name, .implements = implementation, .requiredCapabilities = capabilities, .invalid = false};
  }
  return {.name = {}, .implements = implementation, .requiredCapabilities = capabilities, .invalid = false};
}

template <typename F> class InlineMatchCallback final : public clang::ast_matchers::MatchFinder::MatchCallback {
  F f;
  void run(const clang::ast_matchers::MatchFinder::MatchResult &result) override { f(result); }

public:
  explicit InlineMatchCallback(F f) : f(f) {}
};

template <typename F, typename... M> void runMatch(clang::ASTContext &context, F callback, M... matcher) {
  using namespace clang::ast_matchers;
  InlineMatchCallback cb(callback);
  MatchFinder finder;
  (finder.addMatcher(matcher, &cb), ...);
  finder.matchAST(context);
}
} // namespace

namespace {
struct Callsite {
  clang::CallExpr *callExpr;         // decl of the std::transform call
  clang::Expr *callLambdaArgExpr;    // decl of the lambda arg
  clang::FunctionDecl *calleeDecl;   // decl of the specialised std::transform
  clang::CXXMethodDecl *functorDecl; // decl of the specialised lambda functor, this is the root of the lambda body
  polyregion::runtime::PlatformKind kind;
};
struct Failure {
  const clang::Stmt *callExpr;
  std::string reason;
};
} // namespace

constexpr static auto offloadFunctionName = "__polyregion_offload__";
constexpr static llvm::StringLiteral interfaceAnnotation = "polyregion_interface:";
constexpr static llvm::StringLiteral interfaceFallbackAnnotation = "polyregion_interface_fallback";
constexpr static llvm::StringLiteral interfaceContextAnnotation = "polyregion_interface_context";
constexpr static llvm::StringLiteral hostAlgorithmAnnotation = "polystl_host_algorithm";
constexpr static llvm::StringLiteral hostFallbackAnnotation = "polystl_host_fallback";

namespace {
struct InterfaceSite {
  clang::CallExpr *call;
  clang::FunctionDecl *callee;
  std::string packageName;
  std::string declaration;
  clang::SourceLocation origin;
};
struct InterfaceOutcome {
  std::string text;
  bool hostRun;
};
} // namespace

static std::optional<std::pair<std::string, std::string>> interfaceIdentity(const clang::FunctionDecl *decl) {
  return decl->attrs() | collect_first([](const auto *attr) -> std::optional<std::pair<std::string, std::string>> {
           const auto *annotation = llvm::dyn_cast<clang::AnnotateAttr>(attr);
           if (!annotation || !annotation->getAnnotation().starts_with(interfaceAnnotation)) return {};
           const auto payload = annotation->getAnnotation().drop_front(interfaceAnnotation.size());
           const auto [packageName, declaration] = payload.split(':');
           if (!packageName.empty() && !declaration.empty() && !declaration.contains(':'))
             return std::pair(packageName.str(), declaration.str());
           return {};
         });
}

static bool hasInterfaceFallback(const clang::FunctionDecl *decl) {
  return decl->attrs() | exists([](const auto *attr) {
           const auto *annotation = llvm::dyn_cast<clang::AnnotateAttr>(attr);
           return annotation && annotation->getAnnotation() == interfaceFallbackAnnotation;
         });
}

static size_t interfaceContextParameters(const clang::FunctionDecl *decl) {
  return decl->attrs() | exists([](const auto *attr) {
           const auto *annotation = llvm::dyn_cast<clang::AnnotateAttr>(attr);
           return annotation && annotation->getAnnotation() == interfaceContextAnnotation;
         })
             ? 1
             : 0;
}

struct HostFallbackCallFinder final : clang::RecursiveASTVisitor<HostFallbackCallFinder> {
  bool found = false;
  bool VisitCallExpr(clang::CallExpr *call) {
    const auto *callee = call->getDirectCallee();
    if (callee && hasAnnotation(callee, hostFallbackAnnotation)) found = true;
    return !found;
  }
};

static bool callsHostFallback(const clang::FunctionDecl *decl) {
  HostFallbackCallFinder finder;
  if (auto *body = decl->getBody()) finder.TraverseStmt(body);
  return finder.found;
}

static Vector<InterfaceSite> interfaceSites(clang::ASTContext &context) {
  using namespace clang::ast_matchers;
  Vector<InterfaceSite> results;
  runMatch(
      context,
      [&](const MatchFinder::MatchResult &result) {
        const auto *call = result.Nodes.getNodeAs<clang::CallExpr>("interfaceCall");
        const auto *callee = result.Nodes.getNodeAs<clang::FunctionDecl>("interfaceDecl");
        if (call && callee)
          if (const auto identity = interfaceIdentity(callee))
            results.emplace_back(InterfaceSite{.call = const_cast<clang::CallExpr *>(call),
                                               .callee = const_cast<clang::FunctionDecl *>(callee),
                                               .packageName = identity->first,
                                               .declaration = identity->second,
                                               .origin = call->getExprLoc()});
      },
      callExpr(callee(functionDecl(hasAttr(clang::attr::Annotate)).bind("interfaceDecl"))).bind("interfaceCall"));
  return results;
}

static void rejectHostRun(clang::DiagnosticsEngine &D, const clang::SourceLocation loc, const llvm::StringRef name) {
  emit(D, loc, clang::DiagnosticsEngine::Error,
       POLYREGION_DIAG_POLYSTL "std::%0 with a parallel execution policy would run on the host, which -fstdpar-require-offload "
                               "rejects; link a Spectra package to offload it",
       name);
}

static void reportHostAlgorithms(clang::ASTContext &context, clang::DiagnosticsEngine &D, const bool requireOffload) {
  using namespace clang::ast_matchers;
  runMatch(
      context,
      [&](const MatchFinder::MatchResult &result) {
        const auto *call = result.Nodes.getNodeAs<clang::CallExpr>("hostAlgorithmCall");
        const auto *callee = result.Nodes.getNodeAs<clang::FunctionDecl>("hostAlgorithmDecl");
        if (!call || !callee || call->getNumArgs() == 0) return;
        const auto host = callee->attrs() | exists([](const auto *attr) {
                            const auto *annotation = llvm::dyn_cast<clang::AnnotateAttr>(attr);
                            return annotation && annotation->getAnnotation() == hostAlgorithmAnnotation;
                          });
        if (!host) return;
        const auto *policy = call->getArg(0)->getType()->getAsCXXRecordDecl();
        if (policy && policy->getName() == "sequenced_policy") return;
        if (requireOffload) rejectHostRun(D, call->getExprLoc(), callee->getName());
        else
          emit(D, call->getExprLoc(), clang::DiagnosticsEngine::Remark,
               POLYREGION_DIAG_POLYSTL "std::%0 with a parallel execution policy runs on the host; link a Spectra package to offload it",
               callee->getName());
      },
      callExpr(callee(functionDecl(hasAttr(clang::attr::Annotate)).bind("hostAlgorithmDecl"))).bind("hostAlgorithmCall"));
}

static Vector<const clang::FunctionDecl *> interfaceCallableIdentities(const InterfaceSite &site) {
  Vector<const clang::FunctionDecl *> identities;
  identities.reserve(site.call->getNumArgs());
  for (size_t i = interfaceContextParameters(site.callee); i < site.call->getNumArgs(); ++i) {
    const auto *argument = site.call->getArg(i)->IgnoreUnlessSpelledInSource();
    const auto *record = argument->getType()->getAsCXXRecordDecl();
    const clang::FunctionDecl *callable = nullptr;
    if (record) {
      if (record->isLambda()) callable = record->getLambdaCallOperator();
      else {
        const auto methods = record->methods() | filter([](const auto *method) {
                               return method->getOverloadedOperator() == clang::OO_Call && method->doesThisDeclarationHaveABody();
                             })
                             | to_vector();
        if (methods.size() == 1) callable = methods.front();
      }
    } else if (argument->getType()->isFunctionPointerType()) {
      const clang::Expr *referenced = argument->IgnoreParenImpCasts();
      if (const auto *address = llvm::dyn_cast<clang::UnaryOperator>(referenced); address && address->getOpcode() == clang::UO_AddrOf)
        referenced = address->getSubExpr()->IgnoreParenImpCasts();
      if (const auto *ref = llvm::dyn_cast<clang::DeclRefExpr>(referenced)) callable = llvm::dyn_cast<clang::FunctionDecl>(ref->getDecl());
    }
    identities.emplace_back(callable ? callable->getCanonicalDecl() : nullptr);
  }
  return identities;
}

static std::string interfaceKey(const clang::CompilerInstance &CI, clang::ASTNameGenerator &names, const InterfaceSite &site) {
  llvm::MD5 md5;
  md5.update(CI.getFrontendOpts().Inputs.empty() ? llvm::StringRef{} : CI.getFrontendOpts().Inputs.front().getFile());
  md5.update(site.packageName);
  md5.update(site.declaration);
  md5.update(names.getName(site.callee));
  return md5.final().digest().str().str();
}

namespace {
struct PreparedInterfaceCall {
  InterfaceSite site;
  const polyfront::package::Archive *archive;
  std::vector<Type::Any> argumentTypes;
  std::vector<ProgramTypeSize> typeSizes;
  std::vector<Function> consumerFunctions;
  std::vector<StructDef> consumerDefinitions;
  std::string suffix;
  std::string entryName;
};
} // namespace

static std::optional<PreparedInterfaceCall> prepareInterfaceCall(const clang::CompilerInstance &CI, clang::ASTContext &C,
                                                                 clang::ASTNameGenerator &names, const InterfaceSite &site,
                                                                 const polyfront::package::Archive &archive) {
  auto &D = CI.getDiagnostics();
  Remapper remapper(C);
  Remapper::RemapContext context;
  std::vector<Type::Any> argumentTypes;
  std::vector<ProgramTypeSize> typeSizes;
  const auto leading = interfaceContextParameters(site.callee);
  for (const auto *parameter : site.callee->parameters().drop_front(leading)) {
    const auto type = remapper.handleType(parameter->getType(), context);
    argumentTypes.emplace_back(type);
    const auto sized = parameter->getType()->isPointerType() ? parameter->getType()->getPointeeType() : parameter->getType();
    const auto sizeKey = type.get<Type::Ptr>() ? type.get<Type::Ptr>()->comp : type;
    const auto sizeInBytes = static_cast<int32_t>(C.getTypeSize(sized) / 8);
    if (!sizeKey.is<Type::Nothing>() && sizeInBytes > 0) typeSizes.emplace_back(sizeKey, sizeInBytes);
  }
  std::unordered_set<std::string> boundCallables;
  for (size_t i = leading; i < site.call->getNumArgs(); ++i) {
    const auto *argument = site.call->getArg(i)->IgnoreUnlessSpelledInSource();
    const auto *record = argument->getType()->getAsCXXRecordDecl();
    const clang::FunctionDecl *callable = nullptr;
    if (record) {
      if (record->isLambda()) callable = record->getLambdaCallOperator();
      else {
        const auto methods = record->methods() | filter([](const auto *method) {
                               return method->getOverloadedOperator() == clang::OO_Call && method->doesThisDeclarationHaveABody();
                             })
                             | to_vector();
        if (methods.size() > 1) {
          emit(D, argument->getExprLoc(), clang::DiagnosticsEngine::Error,
               POLYREGION_DIAG_POLYSTL "library callable has an ambiguous operator()");
          return {};
        }
        callable = methods | head_maybe() | get_or_else(static_cast<clang::CXXMethodDecl *>(nullptr));
      }
    } else if (argument->getType()->isFunctionPointerType()) {
      const clang::Expr *referenced = argument->IgnoreParenImpCasts();
      if (const auto *address = llvm::dyn_cast<clang::UnaryOperator>(referenced); address && address->getOpcode() == clang::UO_AddrOf)
        referenced = address->getSubExpr()->IgnoreParenImpCasts();
      if (const auto *ref = llvm::dyn_cast<clang::DeclRefExpr>(referenced)) callable = llvm::dyn_cast<clang::FunctionDecl>(ref->getDecl());
    }
    if (!callable) continue;
    if (callable->isTemplated()) {
      emit(D, argument->getExprLoc(), clang::DiagnosticsEngine::Error,
           POLYREGION_DIAG_POLYSTL "generic library callables require a concrete operator() specialization");
      return {};
    }
    auto [name, function] = remapper.handleCall(callable, context);
    if (!hasAnnotation(callable, POLYREGION_ELEMENT_ANNOTATION) && boundCallables.emplace(name).second)
      function->body = Remapper::boundElementBody(function->body, function->decl.rtn);
    auto args = function->decl.args;
    const auto leadingReceiver = !args.empty() && args.front().named.symbol == conventions::ThisReceiver;
    const auto receiver = leadingReceiver ? Opt<Arg>{args.front()} : function->decl.receiver;
    if (leadingReceiver) args.erase(args.begin());
    const bool stateful = record && (!record->isEmpty() || (function->collect_all<Term::Select>() ^ exists([](const auto &select) {
                                                              return select.root.symbol == conventions::ThisReceiver;
                                                            })));
    function->decl = function->decl.withArgs(args).withReceiver(stateful ? receiver : Opt<Arg>{}).withAffinity(FunctionAffinity::Host());
    argumentTypes[i - leading] = stateful ? remapper.handleType(argument->getType(), context) : Type::FnRef(function->decl.name).widen();
  }
  const auto returnType = remapper.handleType(site.callee->getReturnType(), context);
  if (!site.callee->getReturnType()->isVoidType())
    typeSizes.emplace_back(returnType, static_cast<int32_t>(C.getTypeSize(site.callee->getReturnType()) / 8));
  const auto publicName = Sym(site.declaration ^ split('.'));
  const auto suffix = interfaceKey(CI, names, site);
  const auto entryName = "__polyregion_package_program_" + suffix;
  auto callerFns = context.functions | values() | map([](const auto &function) { return *function; }) | to_vector();
  const auto callerDefs = context.structs | values() | map([](const auto &definition) { return *definition; }) | to_vector();
  callerFns.emplace_back(program::importRoot(entryName, publicName, argumentTypes, returnType));
  return PreparedInterfaceCall{.site = site,
                               .archive = &archive,
                               .argumentTypes = std::move(argumentTypes),
                               .typeSizes = std::move(typeSizes),
                               .consumerFunctions = std::move(callerFns),
                               .consumerDefinitions = callerDefs,
                               .suffix = suffix,
                               .entryName = entryName};
}

namespace {
struct InterfaceModuleResource {
  clang::VarDecl *image;
  clang::VarDecl *features;
};
} // namespace

static clang::VarDecl *mkStaticByteArray(clang::ASTContext &C, clang::DeclContext *context, const std::string &name,
                                         const llvm::StringRef bytes) {
  const auto type = mkConstArrTy(C, C.getConstType(C.UnsignedCharTy), bytes.size() + 1);
  auto *literal = clang::StringLiteral::Create(C, bytes, clang::StringLiteralKind::Ordinary, false, type, {{}});
  auto *declaration = clang::VarDecl::Create(C, context, {}, {}, &C.Idents.get(name), type, nullptr, clang::SC_Static);
  declaration->setInit(literal);
  declaration->setInitStyle(clang::VarDecl::InitializationStyle::CInit);
  return declaration;
}

template <typename T, typename Allocator>
  requires(sizeof(T) == 1)
static clang::VarDecl *mkStaticByteArray(clang::ASTContext &C, clang::DeclContext *context, const std::string &name,
                                         const std::vector<T, Allocator> &bytes) {
  return mkStaticByteArray(C, context, name,
                           llvm::StringRef(bytes.empty() ? "" : reinterpret_cast<const char *>(bytes.data()), bytes.size()));
}

namespace {
struct BoundInterfaceGroup {
  std::string entryName;
  std::string suffix;
  const polyast::CompileBundle *compiled;
  std::vector<InterfaceModuleResource> resources;
};
} // namespace

static void materializeInterfaceCall(const clang::CompilerInstance &CI, clang::ASTContext &C, const PreparedInterfaceCall &prepared,
                                     const std::vector<BoundInterfaceGroup> &groups) {
  const auto &site = prepared.site;
  const auto &argumentTypes = prepared.argumentTypes;
  auto &S = CI.getSema();
  std::vector<clang::QualType> entryTypes;
  std::vector<clang::Expr *> entryArgs;
  const auto leading = interfaceContextParameters(site.callee);
  auto *contextArg =
      leading ? mkLoad(C, site.callee->getParamDecl(0)) : mkCall(C, mkExternCFn(C, "polyrt_context_current", C.VoidPtrTy, {}), {});
  entryTypes.emplace_back(C.VoidPtrTy);
  entryArgs.emplace_back(contextArg);
  clang::VarDecl *resultDecl = nullptr;
  for (size_t index = 0; index < argumentTypes.size(); ++index) {
    if (program::importArgumentMode(argumentTypes[index]) == program::ImportArgumentMode::OmittedCallable) continue;
    auto *parameter = site.callee->getParamDecl(index + leading);
    if (program::importArgumentMode(argumentTypes[index]) == program::ImportArgumentMode::DirectPointer) {
      entryTypes.emplace_back(parameter->getType());
      entryArgs.emplace_back(mkLoad(C, parameter));
    } else {
      entryTypes.emplace_back(C.getPointerType(parameter->getType()));
      entryArgs.emplace_back(S.CreateBuiltinUnaryOp({}, clang::UO_AddrOf, mkDeclRef(C, parameter)).get());
    }
  }
  if (!site.callee->getReturnType()->isVoidType()) {
    const auto type = site.callee->getReturnType();
    resultDecl = clang::VarDecl::Create(C, site.callee, {}, {}, &C.Idents.get("__polyregion_interface_result"), type,
                                        C.getTrivialTypeSourceInfo(type), clang::SC_None);
    entryTypes.emplace_back(C.getPointerType(type));
    entryArgs.emplace_back(S.CreateBuiltinUnaryOp({}, clang::UO_AddrOf, mkDeclRef(C, resultDecl)).get());
  }
  auto *contextAcquire = mkExternCppFn(C, "polyrt_context_acquire_or_throw", C.VoidTy, {C.VoidPtrTy});
  auto *contextRelease = mkExternCppFn(C, "polyrt_context_release_or_throw", C.VoidTy, {C.VoidPtrTy});
  auto *rethrowAssert = mkExternCFn(C, "polyregion_polystl_rethrow_package_assert", C.VoidTy, {C.BoolTy});
  auto *fallback = hasInterfaceFallback(site.callee) ? site.callee->getBody() : nullptr;
  const auto boolLit = [&](const bool value) { return new (C) clang::CXXBoolLiteralExpr(value, C.BoolTy, {}); };
  std::vector<clang::Stmt *> statements;
  if (resultDecl) statements.emplace_back(new (C) clang::DeclStmt(clang::DeclGroupRef(resultDecl), {}, {}));
  clang::VarDecl *boundDecl = nullptr;
  if (fallback) {
    boundDecl = clang::VarDecl::Create(C, site.callee, {}, {}, &C.Idents.get("__polyregion_interface_bound"), C.BoolTy,
                                       C.getTrivialTypeSourceInfo(C.BoolTy), clang::SC_None);
    boundDecl->setInit(boolLit(false));
    statements.emplace_back(new (C) clang::DeclStmt(clang::DeclGroupRef(boundDecl), {}, {}));
  }
  statements.emplace_back(mkCall(C, rethrowAssert, {boolLit(true)}));
  statements.emplace_back(mkCall(C, contextAcquire, {contextArg}));
  const auto protectedBegin = statements.size();
  auto *remoteLoad = mkExternCFn(C, "polyrt_remote_load", C.BoolTy,
                                 {C.VoidPtrTy, constCharStarTy(C), C.IntTy, C.IntTy, C.getSizeType(), C.getPointerType(constCharStarTy(C)),
                                  C.getSizeType(), C.getPointerType(C.getConstType(C.UnsignedCharTy))});
  const auto joinAnd = [&](clang::Expr *acc, clang::Expr *next) -> clang::Expr * {
    return S.CreateBuiltinBinOp({}, clang::BO_LAnd, acc, next).get();
  };
  std::vector<std::map<std::string, clang::VarDecl *>> groupLoaded(groups.size());
  for (size_t group = 0; group < groups.size(); ++group) {
    const auto &[entryName, suffix, compiled, resources] = groups[group];
    auto &loadedModules = groupLoaded[group];
    for (size_t index = 0; index < compiled->remoteModules.size(); ++index) {
      const auto &object = compiled->remoteModules[index];
      const auto &moduleName = object.moduleName;
      auto [loadedEntry, inserted] = loadedModules.try_emplace(moduleName, nullptr);
      if (inserted) {
        auto *loaded = clang::VarDecl::Create(
            C, site.callee, {}, {}, &C.Idents.get("__polyregion_package_loaded_" + suffix + "_" + std::to_string(loadedModules.size() - 1)),
            C.BoolTy, C.getTrivialTypeSourceInfo(C.BoolTy), clang::SC_None);
        loaded->setInit(boolLit(false));
        loadedEntry->second = loaded;
        statements.emplace_back(new (C) clang::DeclStmt(clang::DeclGroupRef(loaded), {}, {}));
      }
      polyfront::recordRemoteImage(moduleName, object.kind, object.format, object.features);
      auto *image = resources[index].image;
      clang::Expr *featureData = mkNullPtrLit(C, constCharStarTy(C));
      if (!object.features.empty()) {
        auto *features = resources[index].features;
        featureData = mkArrayToPtrDecay(C, C.getPointerType(constCharStarTy(C)), mkDeclRef(C, features));
      }
      auto *load =
          mkCall(C, remoteLoad,
                 {contextArg, mkArrayToPtrDecay(C, constCharStarTy(C), mkStrLit(C, moduleName)),
                  mkIntLit(C, C.IntTy, static_cast<int>(object.kind)), mkIntLit(C, C.IntTy, static_cast<int>(object.format)),
                  mkIntLit(C, C.getSizeType(), object.features.size()), featureData, mkIntLit(C, C.getSizeType(), object.image.size()),
                  mkArrayToPtrDecay(C, C.getPointerType(C.getConstType(C.UnsignedCharTy)), mkDeclRef(C, image))});
      auto *loaded = loadedEntry->second;
      auto *anyLoaded = S.CreateBuiltinBinOp({}, clang::BO_LOr, load, mkLoad(C, loaded)).get();
      statements.emplace_back(S.CreateBuiltinBinOp({}, clang::BO_Assign, mkDeclRef(C, loaded), anyLoaded).get());
    }
  }
  auto *requireLoaded = mkExternCFn(C, "polyrt_remote_require_loaded", C.VoidTy, {C.VoidPtrTy, constCharStarTy(C), C.BoolTy});
  const auto allLoaded = [&](const size_t group) -> clang::Expr * {
    return groupLoaded[group] | fold_left(static_cast<clang::Expr *>(boolLit(true)), [&](clang::Expr *acc, const auto &module) {
             return joinAnd(acc, mkLoad(C, module.second));
           });
  };
  const auto requireAllLoaded = [&](const size_t group) {
    std::vector<clang::Stmt *> required;
    for (const auto &[moduleName, loaded] : groupLoaded[group])
      required.emplace_back(
          mkCall(C, requireLoaded, {contextArg, mkArrayToPtrDecay(C, constCharStarTy(C), mkStrLit(C, moduleName)), mkLoad(C, loaded)}));
    return required;
  };
  const auto entryCall = [&](const size_t group) {
    return mkCall(C, mkExternCFn(C, groups[group].entryName, C.VoidTy, entryTypes), entryArgs);
  };
  if (!fallback && groups.size() == 1) {
    for (auto *required : requireAllLoaded(0))
      statements.emplace_back(required);
    statements.emplace_back(entryCall(0));
    statements.emplace_back(mkCall(C, rethrowAssert, {boolLit(false)}));
  } else {
    std::vector<size_t> order(groups.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_partition(order.begin(), order.end(), [&](const size_t group) { return !groupLoaded[group].empty(); });
    clang::Stmt *chain = nullptr;
    if (!fallback) chain = clang::CompoundStmt::Create(C, requireAllLoaded(order.back()), {}, {}, {});
    else {
      auto *remoteFallback = mkExternCFn(C, "polyrt_remote_fallback", C.VoidTy, {constCharStarTy(C)});
      // the explicit-context fallback body decides per context, so the process-wide policy is not consulted
      const std::vector<clang::Stmt *> miss =
          leading ? std::vector<clang::Stmt *>{}
                  : std::vector<clang::Stmt *>{
                        mkCall(C, remoteFallback, {mkArrayToPtrDecay(C, constCharStarTy(C), mkStrLit(C, site.declaration))})};
      chain = clang::CompoundStmt::Create(C, miss, {}, {}, {});
    }
    for (const auto group : order ^ reverse()) {
      std::vector<clang::Stmt *> run{entryCall(group), mkCall(C, rethrowAssert, {boolLit(false)})};
      if (fallback) run.emplace_back(S.CreateBuiltinBinOp({}, clang::BO_Assign, mkDeclRef(C, boundDecl), boolLit(true)).get());
      chain = clang::IfStmt::Create(C, {}, clang::IfStatementKind::Ordinary, nullptr, nullptr, allLoaded(group), {}, {},
                                    clang::CompoundStmt::Create(C, run, {}, {}, {}), {}, chain);
    }
    statements.emplace_back(chain);
  }
  const std::vector<clang::Stmt *> protectedStatements(statements.begin() + protectedBegin, statements.end());
  statements.erase(statements.begin() + protectedBegin, statements.end());
  auto *release = mkCall(C, contextRelease, {contextArg});
  auto *rethrow = new (C) clang::CXXThrowExpr(nullptr, C.VoidTy, {}, false);
  const std::vector<clang::Stmt *> handlerStatements{release, rethrow};
  auto *handlerBody = clang::CompoundStmt::Create(C, handlerStatements, {}, {}, {});
  auto *handler = new (C) clang::CXXCatchStmt({}, nullptr, handlerBody);
  auto *tryBody = clang::CompoundStmt::Create(C, protectedStatements, {}, {}, {});
  const std::vector<clang::Stmt *> handlers{handler};
  statements.emplace_back(clang::CXXTryStmt::Create(C, {}, tryBody, handlers));
  statements.emplace_back(mkCall(C, contextRelease, {contextArg}));
  auto *ret = clang::ReturnStmt::Create(C, {}, resultDecl ? mkLoad(C, resultDecl) : nullptr, nullptr);
  if (!fallback) {
    if (resultDecl) statements.emplace_back(ret);
    site.callee->setBody(clang::CompoundStmt::Create(C, statements, {}, {}, {}));
    return;
  }
  statements.emplace_back(
      clang::IfStmt::Create(C, {}, clang::IfStatementKind::Ordinary, nullptr, nullptr, mkLoad(C, boundDecl), {}, {}, ret));
  auto *contextAvailable = mkExternCFn(C, "polyrt_context_available", C.BoolTy, {C.VoidPtrTy, constCharStarTy(C)});
  auto *available = mkCall(C, contextAvailable, {contextArg, mkArrayToPtrDecay(C, constCharStarTy(C), mkStrLit(C, site.declaration))});
  const std::vector<clang::Stmt *> body{clang::IfStmt::Create(C, {}, clang::IfStatementKind::Ordinary, nullptr, nullptr, available, {}, {},
                                                              clang::CompoundStmt::Create(C, statements, {}, {}, {})),
                                        fallback};
  site.callee->setBody(clang::CompoundStmt::Create(C, body, {}, {}, {}));
}

static void remarkInterfaceSite(clang::DiagnosticsEngine &D, const InterfaceSite &site, const std::string &outcome) {
  emit(D, site.origin, clang::DiagnosticsEngine::Remark, POLYREGION_DIAG_POLYSTL "%0 %1", site.declaration, outcome);
}

static void reportInterfaceOutcome(clang::DiagnosticsEngine &D, const InterfaceSite &site, const std::string &outcome, const bool hostRun,
                                   const bool requireOffload) {
  if (requireOffload && hostRun) rejectHostRun(D, site.origin, site.callee->getName());
  else remarkInterfaceSite(D, site, outcome);
}

static void compileInterfaceCalls(const polyfront::Options &opts, clang::CompilerInstance &CI, clang::ASTContext &C,
                                  const std::vector<PreparedInterfaceCall> &prepared,
                                  polystl::PackageProgramBitcodes &packageProgramBitcodes,
                                  std::map<const clang::FunctionDecl *, InterfaceOutcome> &outcomes) {
  if (prepared.empty()) return;
  auto &D = CI.getDiagnostics();
  const auto entryTarget = polyfront::objectTargetFor(CI.getTarget().getTriple());
  if (!entryTarget) {
    emit(D, prepared.front().site.call->getExprLoc(), clang::DiagnosticsEngine::Error,
         POLYREGION_DIAG_POLYSTL "linked package program does not support target architecture: %0",
         CI.getTarget().getTriple().getArchName());
    return;
  }
  const auto declaredCapabilities = opts.libraryCapabilities.empty()
                                        ? polyfront::package::packageCapabilities()
                                        : std::vector<std::string>(opts.libraryCapabilities.begin(), opts.libraryCapabilities.end());
  if (const auto errors = polyfront::capabilityErrors(declaredCapabilities); !errors.empty()) {
    emit(D, prepared.front().site.call->getExprLoc(), clang::DiagnosticsEngine::Error, POLYREGION_DIAG_POLYSTL "%0",
         errors ^ mk_string("; "));
    return;
  }
  const auto groups = polyfront::package::capabilityGroups(declaredCapabilities, opts.targets);
  const auto &targetCPU = CI.getTarget().getTargetOpts().CPU;
  auto *translationUnit = C.getTranslationUnitDecl();
  // a bundle with unfit reasons keeps the call, so the interface's inline fallback body runs
  using CompileResult = polyfront::package::Checked<CompileBundle>;
  using GroupResults = std::vector<CompileResult>;
  const auto unfit = [](std::string reason) -> CompileResult {
    return {.value = CompileBundle({}, {}, {}, {std::move(reason)}, {}), .errors = {}};
  };
  const auto entryNameFor = [&](const PreparedInterfaceCall &item, const size_t group) {
    return item.entryName + polyfront::package::groupEntrySuffix(groups.size(), group);
  };
  const auto consumerFunctionsFor = [&](const PreparedInterfaceCall &item, const size_t group) {
    const auto entryName = entryNameFor(item, group);
    auto consumerFunctions = item.consumerFunctions;
    for (auto &function : consumerFunctions)
      if (function.decl.name == Sym({item.entryName})) function.decl.name = Sym({entryName});
    return consumerFunctions;
  };

  std::vector<GroupResults> results(prepared.size());
  std::vector<std::shared_ptr<const polyast::Package>> selections(prepared.size());
  std::vector<std::vector<size_t>> pending(groups.size());
  for (size_t index = 0; index < prepared.size(); ++index) {
    const auto &item = prepared[index];
    const bool fallback = hasInterfaceFallback(item.site.callee);
    if (fallback && !item.archive->entriesByDeclaration.contains(item.site.declaration)) {
      results[index] = GroupResults(groups.size(), unfit(polyfront::package::undeclaredReason(*item.archive, item.site.declaration)));
      continue;
    }
    auto selected = polyfront::package::loadPackageHeaders(*item.archive, item.site.declaration);
    if (!selected) {
      results[index] = {CompileResult{.value = {}, .errors = std::move(selected.errors)}};
      continue;
    }
    selections[index] = std::make_shared<const polyast::Package>(std::move(*selected.value));
    results[index].resize(groups.size());
    for (size_t group = 0; group < groups.size(); ++group) {
      const auto &capabilities = groups[group].capabilities;
      if (fallback && !polyfront::package::satisfiable(*selections[index], item.site.declaration, capabilities))
        results[index][group] = unfit(polyfront::package::unsatisfiedReason(capabilities));
      else pending[group].emplace_back(index);
    }
  }

  const auto compileSite = [&](const size_t group, const size_t index) -> CompileResult {
    const auto &item = prepared[index];
    const auto request = ProgramLinkRequest(polyfront::package::mergeSelections({selections[index].get()}),
                                            polyfront::packageProgram(consumerFunctionsFor(item, group), item.consumerDefinitions),
                                            groups[group].capabilities, item.typeSizes, std::nullopt, groups[group].logicalAddressing);
    auto compiled = polyfront::package::compileProgram(request, opts.executable, *entryTarget,
                                                       polyfront::objectCPUFor(CI.getTarget().getTriple(), targetCPU),
                                                       groups[group].targets, opts.stackDepth, {item.archive->path});
    if (!compiled) return CompileResult{.value = {}, .errors = compiled.errors};
    auto slice = polyfront::package::sliceBundle(*compiled.value, entryNameFor(item, group), {});
    if (slice && slice.value->unfit.empty()) slice.value->hostObject = std::move(compiled.value->hostObject);
    return slice;
  };

  struct Task {
    size_t group;
    size_t index;
  };
  std::vector<Task> tasks;
  for (size_t group = 0; group < groups.size(); ++group)
    for (const auto index : pending[group])
      tasks.push_back({group, index});
  llvm::StdThreadPool pool(llvm::hardware_concurrency(env::jobs(env::PolycJobs, 1)));
  std::vector<std::shared_future<std::unique_ptr<CompileResult>>> futures;
  for (const auto &task : tasks)
    futures.emplace_back(
        pool.async([&compileSite, &task] { return std::make_unique<CompileResult>(compileSite(task.group, task.index)); }));
  for (size_t at = 0; at < tasks.size(); ++at)
    results[tasks[at].index][tasks[at].group] = std::move(*futures[at].get());
  const auto consume = [&](const PreparedInterfaceCall &item, GroupResults results) {
    const auto location = item.site.call->getExprLoc();
    if (const auto failed = std::find_if(results.begin(), results.end(), [](const auto &result) { return !result; });
        failed != results.end()) {
      emit(D, location, clang::DiagnosticsEngine::Error, POLYREGION_DIAG_POLYSTL "%0", failed->errors ^ mk_string("; "));
      return;
    }
    const auto fallback = hasInterfaceFallback(item.site.callee);
    std::vector<size_t> bound;
    for (size_t group = 0; group < results.size(); ++group)
      if (results[group].value->unfit.empty()) bound.emplace_back(group);
    if (bound.empty()) {
      const auto reasons = results ^ flat_map([](const auto &result) { return result.value->unfit; }) ^ distinct() ^ mk_string("; ");
      if (!fallback) {
        emit(D, location, clang::DiagnosticsEngine::Error, POLYREGION_DIAG_POLYSTL "%0", reasons);
        return;
      }
      const auto outcome = "uses the inline body: " + reasons;
      const auto hostRun = callsHostFallback(item.site.callee);
      reportInterfaceOutcome(D, item.site, outcome, hostRun, opts.requireOffload);
      outcomes.emplace(item.site.callee->getCanonicalDecl(), InterfaceOutcome{outcome, hostRun});
      return;
    }
    const auto implementations = bound ^ flat_map([&](const auto group) { return results[group].value->implementations; }) ^ distinct();
    const auto outcome =
        "bound to " + item.site.packageName + (implementations.empty() ? std::string{} : " (" + (implementations ^ mk_string(", ")) + ")");
    remarkInterfaceSite(D, item.site, outcome);
    outcomes.emplace(item.site.callee->getCanonicalDecl(), InterfaceOutcome{outcome, false});
    std::vector<BoundInterfaceGroup> boundGroups;
    for (const auto group : bound) {
      auto &compiled = results[group].value;
      const auto suffix = item.suffix + polyfront::package::groupEntrySuffix(groups.size(), group);
      if (!compiled->hostObject.empty()) packageProgramBitcodes.emplace_back(std::move(compiled->hostObject));
      std::vector<InterfaceModuleResource> resources;
      resources.reserve(compiled->remoteModules.size());
      for (size_t index = 0; index < compiled->remoteModules.size(); ++index) {
        const auto &object = compiled->remoteModules[index];
        auto *image =
            mkStaticByteArray(C, translationUnit, "__polyregion_package_image_" + suffix + "_" + std::to_string(index), object.image);
        translationUnit->addDecl(image);
        CI.getASTConsumer().HandleTopLevelDecl(clang::DeclGroupRef(image));
        clang::VarDecl *features = nullptr;
        if (!object.features.empty()) {
          features = mkStaticVarDecl(C, translationUnit, "__polyregion_package_features_" + suffix + "_" + std::to_string(index),
                                     mkConstArrTy(C, constCharStarTy(C), object.features.size()),
                                     object.features | map([&](const auto &feature) -> clang::Expr * {
                                       return mkArrayToPtrDecay(C, constCharStarTy(C), mkStrLit(C, feature));
                                     }) | to_vector());
          translationUnit->addDecl(features);
          CI.getASTConsumer().HandleTopLevelDecl(clang::DeclGroupRef(features));
        }
        resources.emplace_back(InterfaceModuleResource{.image = image, .features = features});
      }
      boundGroups.emplace_back(BoundInterfaceGroup{
          .entryName = entryNameFor(item, group), .suffix = suffix, .compiled = &*compiled, .resources = std::move(resources)});
    }
    materializeInterfaceCall(CI, C, item, boundGroups);
  };
  for (size_t index = 0; index < prepared.size(); ++index)
    consume(prepared[index], std::move(results[index]));
}

static Vector<std::variant<Failure, Callsite>> outlinePolyregionOffload(clang::ASTContext &context) {
  using namespace clang::ast_matchers;
  Vector<std::variant<Failure, Callsite>> results;
  runMatch(
      context,
      [&](const MatchFinder::MatchResult &result) {
        if (const auto *const offloadCallExpr = result.Nodes.getNodeAs<clang::CallExpr>(offloadFunctionName)) {
          const auto *const lastArgExpr = offloadCallExpr->getArg(offloadCallExpr->getNumArgs() - 1)->IgnoreUnlessSpelledInSource();
          const auto *const fnDecl = offloadCallExpr->getDirectCallee();
          if (const auto *const lambdaArgCxxRecordDecl = lastArgExpr->getType()->getAsCXXRecordDecl()) {
            // TODO we should support explicit structs with () operator and not just lambdas
            if (auto *const op = lambdaArgCxxRecordDecl->getLambdaCallOperator(); lambdaArgCxxRecordDecl->isLambda() && op) {

              // prototype is <polyregion::runtime::PlatformKind, typename F>; we check the first template arg's type and value
              const auto *const templateArgs = fnDecl->getTemplateSpecializationArgs();
              if (templateArgs->size() != 2) {
                results.emplace_back(
                    Failure{.callExpr = offloadCallExpr,
                            .reason = "Template arity mismatch for " + std::string(offloadFunctionName) + ", expecting 2"});
              } else {
                if (const auto templateArg0 = templateArgs->get(0);
                    templateArg0.getKind() == clang::TemplateArgument::Integral
                    && templateArg0.getIntegralType()->getAsTagDecl()->getName().str() == "PlatformKind") {
                  const auto kind = static_cast<polyregion::runtime::PlatformKind>(templateArg0.getAsIntegral().getExtValue());
                  results.emplace_back(Callsite{.callExpr = const_cast<clang::CallExpr *>(offloadCallExpr),
                                                .callLambdaArgExpr = const_cast<clang::Expr *>(lastArgExpr),
                                                .calleeDecl = const_cast<clang::FunctionDecl *>(fnDecl),
                                                .functorDecl = op,
                                                .kind = kind});
                } else {
                  results.emplace_back(Failure{.callExpr = offloadCallExpr, .reason = "First template kind is not a PlatformKind"});
                }
              }
            } else {
              results.emplace_back(
                  Failure{.callExpr = offloadCallExpr, .reason = "Last arg is not a lambda or does not provide a operator ()"});
            }

          } else {
            results.emplace_back(Failure{.callExpr = offloadCallExpr, .reason = "Last arg is not a valid synthesised lambda record type"});
          }
        } else {
          const auto *const root = result.Nodes.getNodeAs<clang::Stmt>(offloadFunctionName);
          results.emplace_back(Failure{.callExpr = root, .reason = "Unexpected offload definition:" + pretty_string(root, context)});
        }
      },
      callExpr(callee(functionDecl(hasName(offloadFunctionName)))).bind(offloadFunctionName));
  return results;
}

namespace {
void insertKernelImage(clang::DiagnosticsEngine &D, clang::Sema &S, clang::ASTContext &C, const Callsite &c,
                       const polyregion::polyfront::KernelBundle &bundle) {
  const auto fieldWithName = [&](const clang::QualType ty, const auto &fieldName) -> Opt<clang::FieldDecl *> {
    if (const auto *const decl = ty->getAsCXXRecordDecl()) {
      return decl->fields() | find([&](const auto &f) { return f->getName() == fieldName; });
    }
    emit(D, clang::DiagnosticsEngine::Error, POLYREGION_DIAG_POLYSTL "Type %0 cannot be resolved to a CXXRecordDecl. This is a bug.", ty);
    return {};
  };

  const auto typeOfFieldWithName = [&](clang::QualType ty, const auto &fieldName) -> Opt<clang::QualType> {
    return fieldWithName(ty, fieldName) ^ map([&](const auto &f) { return f->getType().getDesugaredType(C); });
  };

  const auto KernelBundleTy = c.calleeDecl->getReturnType()->getPointeeType();
  const auto KernelObjectTy = typeOfFieldWithName(KernelBundleTy, "objects") ^ map([](const auto &t) { return t->getPointeeType(); });
  const auto PlatformKindTy = typeOfFieldWithName(*KernelObjectTy, "kind");
  const auto ModuleFormatTy = typeOfFieldWithName(*KernelObjectTy, "format");
  const auto TargetTy = typeOfFieldWithName(*KernelObjectTy, "target");
  const auto OptLevelTy = typeOfFieldWithName(*KernelObjectTy, "opt");
  const auto TypeLayoutTy = typeOfFieldWithName(KernelBundleTy, "structs") ^ map([](const auto &t) { return t->getPointeeType(); });
  const auto AggregateMemberTy = typeOfFieldWithName(*TypeLayoutTy, "members") ^ map([](const auto &t) { return t->getPointeeType(); });
  const auto TypeLayoutMembersField = fieldWithName(*TypeLayoutTy, "members");

  auto kernelImageDecls = bundle.objects     //
                          | zip_with_index() //
                          | map([&](const auto &ko, const auto &idx) {
                              return mkStaticByteArray(C, c.calleeDecl, fmt::format("__ko_image_data_{}", idx), ko.moduleImage);
                            }) //
                          | to_vector();

  auto kernelFeatureDecls =
      bundle.objects     //
      | zip_with_index() //
      | map([&](const auto &ko, const auto &idx) {
          return mkStaticVarDecl(C, c.calleeDecl, fmt::format("__ko_feature_data_{}", idx),
                                 mkConstArrTy(C, constCharStarTy(C), ko.features.size()),
                                 ko.features ^ map([&](const auto &feature) -> clang::Expr * {
                                   return mkArrayToPtrDecay(C, C.getConstType(C.getPointerType(C.CharTy)), mkStrLit(C, feature));
                                 }));
        }) //
      | to_vector();

  Opt<clang::VarDecl *> kernelProgramDecl;
  if (!bundle.program.empty()) {
    kernelProgramDecl = mkStaticByteArray(C, c.calleeDecl, "__ko_program_data", bundle.program);
  }

  auto *kernelObjectArrayDecl = mkStaticVarDecl(
      C, c.calleeDecl,                                                  //
      "__ko_data",                                                      //
      mkConstArrTy(C, *KernelObjectTy, bundle.objects.size()),          //
      bundle.objects                                                    //
          | zip_with_index()                                            //
          | map([&](const auto &ko, const auto &idx) -> clang::Expr * { //
              return mkInitList(
                  C,               //
                  *KernelObjectTy, //
                  {
                      /*kind         */ S
                          .ImpCastExprToType(mkIntLit(C, C.IntTy, static_cast<std::underlying_type_t<decltype(ko.kind)>>(ko.kind)),
                                             *PlatformKindTy, clang::CastKind::CK_IntegralCast)
                          .get(),
                      /*format       */
                      S.ImpCastExprToType(mkIntLit(C, C.IntTy, static_cast<std::underlying_type_t<decltype(ko.format)>>(ko.format)),
                                          *ModuleFormatTy, clang::CastKind::CK_IntegralCast)
                          .get(),
                      /*featureCount */ mkIntLit(C, C.getSizeType(), ko.features.size()),
                      /*features     */ mkArrayToPtrDecay(C, C.getPointerType(C.CharTy.withConst()), mkDeclRef(C, kernelFeatureDecls[idx])),
                      /*imageLength  */ mkIntLit(C, C.getSizeType(), ko.moduleImage.size()),
                      /*image        */
                      mkArrayToPtrDecay(C, C.getPointerType(C.UnsignedCharTy.withConst()), mkDeclRef(C, kernelImageDecls[idx])),
                      /*target       */
                      S.ImpCastExprToType(mkIntLit(C, C.IntTy, static_cast<std::underlying_type_t<decltype(ko.target)>>(ko.target)),
                                          *TargetTy, clang::CastKind::CK_IntegralCast)
                          .get(),
                      /*arch         */ mkArrayToPtrDecay(C, constCharStarTy(C), mkStrLit(C, ko.arch)),
                      /*pipelineSpec */ mkArrayToPtrDecay(C, constCharStarTy(C), mkStrLit(C, ko.pipelineSpec)),
                      /*opt          */
                      S.ImpCastExprToType(mkIntLit(C, C.IntTy, static_cast<int>(polyregion::compiletime::OptLevel::O3)), *OptLevelTy,
                                          clang::CastKind::CK_IntegralCast)
                          .get(),
                      /*programLength*/ mkIntLit(C, C.getSizeType(), bundle.program.size()),
                      /*program      */
                      bundle.program.empty() ? static_cast<clang::Expr *>(mkNullPtrLit(C, C.UnsignedCharTy.withConst()))
                                             : static_cast<clang::Expr *>(mkArrayToPtrDecay(
                                                   C, C.getPointerType(C.UnsignedCharTy.withConst()), mkDeclRef(C, *kernelProgramDecl))),
                  });
            }) //
          | to_vector());

  auto table = bundle.layouts | values() | map([&](const auto &sl) { return std::pair{Type::Struct(Sym({sl.name}), {}), sl}; }) | to<Map>();

  auto primitiveTypeLayoutsDecls =
      Vector<Type::Any>{
          Type::Float16(), Type::Float32(), Type::Float64(),                 //
          Type::IntU8(),   Type::IntU16(),  Type::IntU32(),  Type::IntU64(), //
          Type::IntS8(),   Type::IntS16(),  Type::IntS32(),  Type::IntS64(), //
          Type::Unit0(),   Type::Bool1(),                                    //
      } //
      | collect([&](const auto &t) {
          return primitiveSize(t) ^ map([&](const auto &sizeInBytes) {
                   return std::pair{
                       t, mkStaticVarDecl(C, c.calleeDecl, fmt::format("__primitive_type_layout_{}", canonicalName(t)), *TypeLayoutTy,
                                          {
                                              /*name        */ mkArrayToPtrDecay(C, constCharStarTy(C), mkStrLit(C, canonicalName(t))),
                                              /*sizeInBytes */ mkIntLit(C, C.getSizeType(), sizeInBytes),
                                              /*alignment   */ mkIntLit(C, C.getSizeType(), sizeInBytes),
                                              /*attrs       */
                                              mkIntLit(C, C.getSizeType(),
                                                       to_underlying(polyregion::runtime::LayoutAttrs::Opaque |     //
                                                                     polyregion::runtime::LayoutAttrs::SelfOpaque | //
                                                                     polyregion::runtime::LayoutAttrs::Primitive)),
                                              /*memberCount */ mkIntLit(C, C.getSizeType(), 0),
                                              /*member      */ mkNullPtrLit(C, *TypeLayoutTy),
                                              /*tag         */ mkIntLit(C, C.getSizeType(), 0),
                                              mkIntLit(C, C.getSizeType(), 0),
                                              mkIntLit(C, C.getSizeType(), 0),
                                              mkIntLit(C, C.getSizeType(), 0),
                                              mkIntLit(C, C.getSizeType(), 0),
                                          })};
                 });
        }) //
      | to<Map>();

  auto TypeLayoutTyNoConst = TypeLayoutTy->withoutLocalFastQualifiers();
  auto *structTypeLayoutArrayDecl =
      mkStaticVarDecl(C, c.calleeDecl, "__struct_type_layouts", mkConstArrTy(C, TypeLayoutTyNoConst, bundle.layouts.size()),
                      bundle.layouts | map([&](const auto &, const auto &sl) -> clang::Expr * {
                        auto attrs = polyregion::runtime::LayoutAttrs::None;
                        if (isSelfOpaque(sl)) attrs |= polyregion::runtime::LayoutAttrs::SelfOpaque;
                        if (isOpaque(sl, table)) attrs |= polyregion::runtime::LayoutAttrs::Opaque;
                        const auto tag = unionTagWords(bundle.unionTags ^ get_maybe(sl.name));
                        return mkInitList(C, TypeLayoutTyNoConst,
                                          {
                                              /*name        */ mkArrayToPtrDecay(C, constCharStarTy(C), mkStrLit(C, sl.name)), //
                                              /*sizeInBytes */ mkIntLit(C, C.getSizeType(), sl.sizeInBytes),                   //
                                              /*alignment   */ mkIntLit(C, C.getSizeType(), sl.alignment),                     //
                                              /*attrs       */ mkIntLit(C, C.getSizeType(), to_underlying(attrs)),             //
                                              /*memberCount */ mkIntLit(C, C.getSizeType(), sl.members.size()),                //
                                              /*member      */ mkNullPtrLit(C, *AggregateMemberTy), // XXX assigned later
                                              /*tag         */ mkIntLit(C, C.getSizeType(), tag[0]),
                                              mkIntLit(C, C.getSizeType(), tag[1]),
                                              mkIntLit(C, C.getSizeType(), tag[2]),
                                              mkIntLit(C, C.getSizeType(), tag[3]),
                                              mkIntLit(C, C.getSizeType(), tag[4]),
                                          });
                      }) | to_vector());

  auto structNameToTypeLayoutIdx = bundle.layouts | values() | map([](const auto &sl) { return sl.name; }) | zip_with_index() | to<Map>();

  auto aggregateMemberArrayDecls = //
      bundle.layouts | values() | zip_with_index() | map([&](const auto &sl, const auto &idx) {
        return std::pair{
            sl.name,
            mkStaticVarDecl(
                C, c.calleeDecl,                                        //
                fmt::format("__aggregate_member_{}", idx),              //
                mkConstArrTy(C, *AggregateMemberTy, sl.members.size()), //
                sl.members                                              //
                    | map([&](const auto &m) -> clang::Expr * {         //
                        const auto [indirections, componentSize] = countIndirectionsAndComponentSize(m.name.tpe, table);
                        const auto typeDecl =
                            extractComponent(m.name.tpe) ^ flat_map([&](const auto &t) {
                              return primitiveTypeLayoutsDecls                      //
                                     ^ get_maybe(t)                                 //
                                     ^ map([&](const auto &decl) -> clang::Expr * { //
                                         return S.CreateBuiltinUnaryOp({}, clang::UnaryOperatorKind::UO_AddrOf, mkDeclRef(C, decl))
                                             .get(); //
                                       })            //
                                     ^ or_else([&] {
                                         return t.template get<Type::Struct>() ^ flat_map([&](const auto &s) {
                                                  return structNameToTypeLayoutIdx //
                                                         ^ get_maybe(fqcn(s.name)) //
                                                         ^ map([&](const auto &layoutIdx) {
                                                             return S
                                                                 .CreateBuiltinBinOp({}, clang::BinaryOperatorKind::BO_Add,
                                                                                     mkDeclRef(C, structTypeLayoutArrayDecl),
                                                                                     mkIntLit(C, C.getSizeType(), layoutIdx))
                                                                 .get();
                                                           });
                                                });
                                       });
                            });

                        const bool readOnly = bundle.readOnlyMembers //
                                              ^ get_maybe(sl.name)   //
                                              ^ exists([&](const auto &ms) { return ms ^ contains(m.name.symbol); });
                        return mkInitList(C,
                                          *AggregateMemberTy,                                                                         //
                                          {/*name            */ mkArrayToPtrDecay(C, constCharStarTy(C), mkStrLit(C, m.name.symbol)), //
                                           /*offsetInBytes   */ mkIntLit(C, C.getSizeType(), m.offsetInBytes),                        //
                                           /*sizeInBytes     */ mkIntLit(C, C.getSizeType(), m.sizeInBytes),                          //
                                           /*ptrIndirections */ mkIntLit(C, C.getSizeType(), indirections),                           //
                                           /*componentSize   */ mkIntLit(C, C.getSizeType(), componentSize.value_or(m.sizeInBytes)),  //
                                           /*type            */ typeDecl ^ get_or_else(mkNullPtrLit(C, *TypeLayoutTy)),               //
                                           /*readOnly        */ mkIntLit(C, C.getSizeType(), readOnly ? 1 : 0)});
                      })
                    | to_vector())};
      }) //
      | to<Map>();

  auto assignTypeLayoutMembers =
      structNameToTypeLayoutIdx //
      ^ to_vector()             //
      ^ map([&](const auto &name, const auto &idx) -> clang::Stmt * {
          auto *const typeLayoutExpr = new (C) clang::ArraySubscriptExpr(
              mkArrayToPtrDecay(C, TypeLayoutTyNoConst, mkDeclRef(C, structTypeLayoutArrayDecl)), mkIntLit(C, C.getSizeType(), idx),
              TypeLayoutTyNoConst, clang::ExprValueKind::VK_LValue, clang::ExprObjectKind::OK_Ordinary, {});
          auto *const lhs = mkMemberExpr(C, typeLayoutExpr, *TypeLayoutMembersField);
          const auto rhs = mkArrayToPtrDecay(C, C.getPointerType(*AggregateMemberTy),
                                             aggregateMemberArrayDecls //
                                                 ^ get_maybe(name)     //
                                                 ^ fold([&](const auto &d) -> clang::Expr * { return mkDeclRef(C, d); },
                                                        [&]() -> clang::Expr * { return mkNullPtrLit(C, *AggregateMemberTy); }));
          return S.CreateBuiltinBinOp({}, clang::BinaryOperatorKind::BO_Assign, lhs, rhs).get();
        });

  const auto interfaceLayoutIdx = bundle.layouts | index_where([&](const auto &exported, const auto &) { return exported; });

  using runtime::KernelBundleField;
  std::array<clang::Expr *, static_cast<size_t>(KernelBundleField::Count)> bundleInit{};
  const auto initField = [&](const KernelBundleField field, clang::Expr *expr) { bundleInit[static_cast<size_t>(field)] = expr; };
  const auto nullFnPtr = [&](const char *name) { return mkNullPtrLit(C, (*typeOfFieldWithName(KernelBundleTy, name))->getPointeeType()); };
  initField(KernelBundleField::ModuleName, mkArrayToPtrDecay(C, constCharStarTy(C), mkStrLit(C, bundle.moduleName)));
  initField(KernelBundleField::ObjectCount, mkIntLit(C, C.getSizeType(), bundle.objects.size()));
  initField(KernelBundleField::Objects, mkArrayToPtrDecay(C, C.getPointerType(*KernelObjectTy), mkDeclRef(C, kernelObjectArrayDecl)));
  initField(KernelBundleField::StructCount, mkIntLit(C, C.getSizeType(), bundle.layouts.size()));
  initField(KernelBundleField::Structs, mkArrayToPtrDecay(C, C.getPointerType(*TypeLayoutTy), mkDeclRef(C, structTypeLayoutArrayDecl)));
  initField(KernelBundleField::InterfaceLayoutIdx, mkIntLit(C, C.getSizeType(), interfaceLayoutIdx));
  initField(KernelBundleField::Metadata, mkArrayToPtrDecay(C, constCharStarTy(C), mkStrLit(C, bundle.metadata)));
  initField(KernelBundleField::MirrorId, mkArrayToPtrDecay(C, constCharStarTy(C), mkStrLit(C, bundle.mirrorId)));
  initField(KernelBundleField::Prelude, nullFnPtr("prelude"));
  initField(KernelBundleField::Postlude, nullFnPtr("postlude"));
  initField(KernelBundleField::Asserts, new (C) clang::CXXBoolLiteralExpr(bundle.asserts, C.BoolTy, {}));
  if (std::find(bundleInit.begin(), bundleInit.end(), nullptr) != bundleInit.end()) raise("KernelBundle initialiser misses a field");

  auto *kernelBundleDecl = mkStaticVarDecl(C, c.calleeDecl, "__kb", KernelBundleTy.withConst(), {bundleInit.begin(), bundleInit.end()});

  // embed the host mirroring BC
  Opt<clang::VarDecl *> hostBcDecl;
  if (!bundle.hostMirrorBitcode.empty()) {
    const auto arrTy =
        C.getConstantArrayType(C.getConstType(C.CharTy), llvm::APInt(C.getTypeSize(C.IntTy), bundle.hostMirrorBitcode.size()), nullptr,
                               clang::ArraySizeModifier::Normal, 0);
    auto *lit = clang::StringLiteral::Create(C, bundle.hostMirrorBitcode, clang::StringLiteralKind::Ordinary, false, arrTy, {{}});
    auto *d = clang::VarDecl::Create(C, c.calleeDecl, {}, {}, &C.Idents.get(std::string("__") + conventions::reflect::MirrorBitcodeGlobal),
                                     arrTy, nullptr, clang::SC_Static);
    d->setInit(lit);
    d->addAttr(clang::UsedAttr::CreateImplicit(C));
    hostBcDecl = d;
  }

  // program data must precede __ko_data, whose initialiser takes its address
  const Vector<clang::Stmt *> newStmts =                                                                                 //
      kernelProgramDecl                                                                                                  //
      | to_vector()                                                                                                      //
      | concat(hostBcDecl)                                                                                               //
      | concat(kernelImageDecls)                                                                                         //
      | concat(primitiveTypeLayoutsDecls | values())                                                                     //
      | append(structTypeLayoutArrayDecl)                                                                                //
      | concat(aggregateMemberArrayDecls | values())                                                                     //
      | concat(kernelFeatureDecls)                                                                                       //
      | append(kernelObjectArrayDecl)                                                                                    //
      | append(kernelBundleDecl)                                                                                         //
      | map([&](const auto &dcl) -> clang::Stmt * { return new (C) clang::DeclStmt(clang::DeclGroupRef(dcl), {}, {}); }) //
      | concat(assignTypeLayoutMembers)                                                                                  //
      | append(clang::ReturnStmt::Create(C, {}, mkDeclRef(C, kernelBundleDecl), {}))                                     //
      | to_vector();

  c.calleeDecl->setBody(clang::CompoundStmt::Create(C, newStmts, {}, {}, {}));
}
} // namespace

namespace polyregion::polystl { namespace {
class OffloadRewriteConsumer final : public clang::ASTConsumer {
  clang::CompilerInstance &CI;
  polyfront::Options opts;
  std::shared_ptr<PackageProgramBitcodes> packageProgramBitcodes;

public:
  OffloadRewriteConsumer(clang::CompilerInstance &CI, polyfront::Options opts,
                         std::shared_ptr<PackageProgramBitcodes> packageProgramBitcodes);
  void HandleTranslationUnit(clang::ASTContext &C) override;
};
}} // namespace polyregion::polystl

OffloadRewriteConsumer::OffloadRewriteConsumer(clang::CompilerInstance &CI, polyfront::Options opts,
                                               std::shared_ptr<PackageProgramBitcodes> packageProgramBitcodes)
    : CI(CI), opts(std::move(opts)), packageProgramBitcodes(std::move(packageProgramBitcodes)) {}

namespace {
struct ExportCollector final : clang::RecursiveASTVisitor<ExportCollector> {
  clang::ASTContext &context;
  clang::DiagnosticsEngine &diag;
  std::vector<PackageExport> exports;
  std::vector<const clang::FunctionDecl *> deviceKernels;
  std::unordered_map<const clang::FunctionDecl *, bool> unsupportedDeviceClosures;
  bool invalid = false;

  ExportCollector(clang::ASTContext &context, clang::DiagnosticsEngine &diag) : context(context), diag(diag) {}

  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  bool shouldVisitTemplateInstantiations() const { return true; }

  bool hasUnsupportedDeviceClosure(const clang::FunctionDecl *fd) {
    if (const auto found = unsupportedDeviceClosures.find(fd); found != unsupportedDeviceClosures.end()) return found->second;
    std::unordered_set<const clang::FunctionDecl *> visited;
    std::function<bool(const clang::FunctionDecl *)> inspect;
    struct ClosureVisitor final : clang::RecursiveASTVisitor<ClosureVisitor> {
      std::function<bool(const clang::FunctionDecl *)> &inspect;
      bool &unsupported;

      ClosureVisitor(std::function<bool(const clang::FunctionDecl *)> &inspect, bool &unsupported)
          : inspect(inspect), unsupported(unsupported) {}

      bool VisitGCCAsmStmt(clang::GCCAsmStmt *stmt) {
        const auto text = stmt->getAsmString();
        unsupported |= text.find("b128") != std::string::npos || text.find("dwordx4") != std::string::npos;
        return !unsupported;
      }

      bool VisitCallExpr(clang::CallExpr *expr) {
        const auto *callee = expr->getDirectCallee();
        const auto *definition = callee ? callee->getDefinition() : nullptr;
        unsupported |= definition && inspect(definition);
        return !unsupported;
      }
    };
    inspect = [&](const clang::FunctionDecl *current) {
      if (!visited.emplace(current).second) return false;
      bool unsupported = false;
      ClosureVisitor(inspect, unsupported).TraverseStmt(current->getBody());
      return unsupported;
    };
    const auto unsupported = inspect(fd);
    unsupportedDeviceClosures.emplace(fd, unsupported);
    return unsupported;
  }

  bool isLiveDeviceKernel(const clang::FunctionDecl *fd) const {
    if (fd->getQualifiedNameAsString() != "rocprim::detail::trampoline_kernel") return true;
    const auto *body = llvm::dyn_cast<clang::CompoundStmt>(fd->getBody());
    if (!body) return false;
    for (const auto *stmt : body->body()) {
      const auto *branch = llvm::dyn_cast<clang::IfStmt>(stmt);
      bool enabled = false;
      if (branch && branch->isConstexpr() && branch->getCond()->EvaluateAsBooleanCondition(enabled, context)) return enabled;
    }
    return false;
  }

  bool VisitFunctionDecl(clang::FunctionDecl *fd) {
    if (fd->doesThisDeclarationHaveABody()) {
      const bool isSpecialisation = fd->getTemplateSpecializationKind() != clang::TSK_Undeclared;
      if ((context.getLangOpts().CUDA || context.getLangOpts().HIP) && context.getLangOpts().CUDAIsDevice
          && fd->hasAttr<clang::CUDAGlobalAttr>() && !fd->getType()->isDependentType()
          && (fd->getDescribedFunctionTemplate() == nullptr || isSpecialisation) && isLiveDeviceKernel(fd)) {
        if (!hasUnsupportedDeviceClosure(fd)) deviceKernels.push_back(fd);
      }
      const auto metadata = packageExportMetadata(fd, diag);
      invalid |= metadata.invalid;
      if (metadata.name)
        exports.push_back(
            {.decl = fd, .name = *metadata.name, .implements = metadata.implements, .requiredCapabilities = metadata.requiredCapabilities});
    }
    return true;
  }
};
} // namespace

// the single architecture a CUDA translation unit's device code is built for, visible to both phases
static std::optional<uint64_t> cudaArchList(clang::Preprocessor &pp) {
  const auto *macro = pp.getMacroInfo(pp.getIdentifierInfo("__CUDA_ARCH_LIST__"));
  if (!macro || macro->getNumTokens() != 1 || !macro->getReplacementToken(0).is(clang::tok::numeric_constant)) return {};
  uint64_t arch = 0;
  if (llvm::StringRef(pp.getSpelling(macro->getReplacementToken(0))).getAsInteger(10, arch)) return {};
  return arch;
}

void OffloadRewriteConsumer::HandleTranslationUnit(clang::ASTContext &C) {
#if LLVM_VERSION_MAJOR >= 23
  auto bypassSandbox = llvm::sys::sandbox::scopedDisable();
#endif
  auto &D = CI.getDiagnostics();
  if (!opts.emitLibraryPath.empty()) {
    ExportCollector collector(C, D);
    collector.TraverseDecl(C.getTranslationUnitDecl());
    if (collector.invalid) return;
    if (collector.exports.empty())
      emit(D, clang::DiagnosticsEngine::Warning,
           POLYREGION_DIAG_POLYSTL
           "-fstdpar-emit-library set but no [[clang::annotate(\"polyregion_export:<identity>\")]] functions found");
    compilePackageProgram(opts, C, D, collector.exports, collector.deviceKernels, cudaArchList(CI.getPreprocessor()), opts.emitLibraryPath);
    return;
  }
  reportHostAlgorithms(C, D, opts.requireOffload);
  for (const auto &r : outlinePolyregionOffload(C))
    r //
        ^ foreach_total(
            [&](const Failure &f) { //
              emit(D, f.callExpr->getBeginLoc(), clang::DiagnosticsEngine::Warning, POLYREGION_DIAG_POLYSTL "Outline failed: %0", f.reason);
            },
            [&](const Callsite &c) { //
              const SpecialisationPathVisitor spv(C);
              const auto specialisationPath = spv.resolve(c.calleeDecl) ^ reverse();
              auto moduleId = specialisationPath | values() | mk_string("->", [&](const auto &callExpr) {
                                const auto l = getLocation(*callExpr, C);
                                std::string name;
                                name += "<";
                                name += l.filename;
                                name += ":";
                                name += std::to_string(l.line);
                                name += ">";
                                return name;
                              });
              // Source locations alone collide across template instantiations (miniBUDE's
              // `fasten_main<PPWI>` has the same line numbers for every PPWI). The runtime's
              // flat moduleName->object map keeps the first kernel and silently mis-dispatches
              // the rest. Disambiguate with the lambda's CXXRecordDecl ID.
              moduleId += fmt::format("@{:x}", c.functorDecl->getParent()->getID());

              const auto bundle = compileRegion(opts, C, D, moduleId, *c.functorDecl,
                                                specialisationPath //
                                                    ^ head_maybe() //
                                                    ^ fold([](const auto &, const auto &callExpr) { return callExpr->getExprLoc(); },
                                                           [&] { return c.callLambdaArgExpr->getExprLoc(); }),
                                                c.kind);

              if (opts.verbose) {
                emit(D, c.callLambdaArgExpr->getExprLoc(), clang::DiagnosticsEngine::Remark,
                     POLYREGION_DIAG_POLYSTL "Outlined function: %0 for %1 (%2)\n", moduleId, std::string(magic_enum::enum_name(c.kind)),
                     (bundle.objects | map([](const auto &o) {
                        return std::string(magic_enum::enum_name(o.format)) + "="
                               + std::to_string(static_cast<float>(o.moduleImage.size()) / 1000) + "KB";
                      }) //
                      | mk_string(", ")));
              }

              insertKernelImage(D, CI.getSema(), C, c, bundle);

            });

  const auto action = CI.getFrontendOpts().ProgramAction;
  const bool emitsCode = action == clang::frontend::EmitAssembly || action == clang::frontend::EmitBC || action == clang::frontend::EmitLLVM
                         || action == clang::frontend::EmitLLVMOnly || action == clang::frontend::EmitCodeGenOnly
                         || action == clang::frontend::EmitObj;
  if (!emitsCode) return;
  std::map<const clang::FunctionDecl *, Vector<const clang::FunctionDecl *>> interfaceCallables;
  std::map<std::string, polyfront::package::Archive> interfacePackages;
  std::vector<PreparedInterfaceCall> preparedInterfaces;
  clang::ASTNameGenerator interfaceNames(C);
  const auto packageRoots =
      opts.libraryPath.empty() ? polyfront::package::packageRoots() : polyfront::package::splitPackageRoots(opts.libraryPath);
  std::vector<InterfaceSite> repeatedInterfaces;
  const auto sites = interfaceSites(C);
  std::optional<SpecialisationPathVisitor> specialisations;
  if (!sites.empty()) specialisations.emplace(C);
  for (auto site : sites) {
    site.origin = specialisations->resolve(site.callee) ^ reverse() ^ head_maybe()
                  ^ fold([](const auto &, const auto *call) { return call->getExprLoc(); }, [&] { return site.origin; });
    if (hasInterfaceFallback(site.callee)) {
      const auto hostRun = callsHostFallback(site.callee);
      if (polyfront::package::packageFiles(site.packageName, packageRoots).empty()) {
        if (hostRun)
          reportInterfaceOutcome(D, site, "uses the inline body: no " + site.packageName + " package on the library path", hostRun,
                                 opts.requireOffload);
        continue;
      }
      if (!C.getLangOpts().CXXExceptions) {
        reportInterfaceOutcome(D, site, "uses the inline body: -fno-exceptions", hostRun, opts.requireOffload);
        continue;
      }
    }
    const auto callableIdentities = interfaceCallableIdentities(site);
    const auto [existing, inserted] = interfaceCallables.emplace(site.callee->getCanonicalDecl(), callableIdentities);
    if (!inserted) {
      if (existing->second != callableIdentities)
        emit(D, site.call->getExprLoc(), clang::DiagnosticsEngine::Error,
             POLYREGION_DIAG_POLYSTL "one interface specialization cannot use conflicting callable identities");
      else repeatedInterfaces.emplace_back(site);
      continue;
    }
    if (!C.getLangOpts().CXXExceptions) {
      emit(D, site.call->getExprLoc(), clang::DiagnosticsEngine::Error,
           POLYREGION_DIAG_POLYSTL "package interface compilation requires C++ exceptions for failure-safe context cleanup");
      continue;
    }
    auto found = interfacePackages.find(site.packageName);
    if (found == interfacePackages.end()) {
      const auto package = polyfront::package::loadPackage(site.packageName, packageRoots);
      if (!package) {
        for (const auto &error : package.errors)
          emit(D, site.call->getExprLoc(), clang::DiagnosticsEngine::Error, POLYREGION_DIAG_POLYSTL "%0", error);
        continue;
      }
      found = interfacePackages.emplace(site.packageName, *package.value).first;
    }
    if (auto prepared = prepareInterfaceCall(CI, C, interfaceNames, site, found->second))
      preparedInterfaces.emplace_back(std::move(*prepared));
  }
  std::map<const clang::FunctionDecl *, InterfaceOutcome> interfaceOutcomes;
  compileInterfaceCalls(opts, CI, C, preparedInterfaces, *packageProgramBitcodes, interfaceOutcomes);
  for (const auto &site : repeatedInterfaces)
    if (const auto outcome = interfaceOutcomes.find(site.callee->getCanonicalDecl()); outcome != interfaceOutcomes.end())
      reportInterfaceOutcome(D, site, outcome->second.text, outcome->second.hostRun, opts.requireOffload);
}

std::unique_ptr<clang::ASTConsumer>
polyregion::polystl::makeOffloadRewriteConsumer(clang::CompilerInstance &CI, const polyfront::Options &opts,
                                                std::shared_ptr<PackageProgramBitcodes> packageProgramBitcodes) {
  return std::make_unique<OffloadRewriteConsumer>(CI, opts, std::move(packageProgramBitcodes));
}
