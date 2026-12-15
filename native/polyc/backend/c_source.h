#pragma once

#include "polyregion/aliases.h"

#include "ast.h"
#include "backend.h"
#include "generated/polyast.h"

namespace polyregion::backend {

using namespace polyregion::polyast;

class CSource : public Backend {

public:
  enum class Dialect : uint8_t {
    C11,
    OpenCL1_1,
    OpenCL2_0,
    MSL1_0,
  };

private:
  Dialect dialect;
  [[nodiscard]] bool openCL() const { return dialect == Dialect::OpenCL1_1 || dialect == Dialect::OpenCL2_0; }
  // OpenCL C 2.0 keeps every pointer generic except where a named space is mandatory: kernel parameters and constant data
  bool kernelBoundary = false;
  [[nodiscard]] bool genericPointer(const TypeSpace::Any &space) const {
    return dialect == Dialect::OpenCL2_0 && !kernelBoundary && !space.template is<TypeSpace::Constant>();
  }
  uint32_t workgroupMemoryBytes;
  Map<std::string, std::vector<std::pair<std::string, Type::Any>>> structDefsByName;
  Set<std::string> unionDefNames;
  Map<std::string, std::string> stringConstNames;
  Map<std::string, std::string> localNames;
  std::string currentFn;
  Set<std::string> fileScopeNames;
  size_t localNameCounter = 0;
  struct LocalUsage {
    uint64_t fixedBytes = 0;
    std::vector<std::string> fixedSizeExprs;
    const Named *dynamic = nullptr;
  };
  static std::vector<Stmt::Var> localArrays(const Function &fn);
  LocalUsage localUsage(const std::vector<Stmt::Var> &localVars);
  std::string hostSpec(const Term::Any &dim, const char *tableEntry, int fallback);
  void bindLocalNames(const Function &fn);
  std::string localName(const std::string &symbol);
  Type::Any resolveFieldType(const Type::Any &owner, const std::string &fieldName) const;
  std::string mkValueCopy(const std::string &lhs, const std::string &rhs, const Type::Any &tpe, int depth) const;
  std::string mkVolatileCopy(const std::string &lhs, const std::string &rhs, const Type::Any &tpe, int depth) const;
  std::string mkVolatileFn(bool load, const Type::Any &tpe, const std::string &space);
  std::optional<std::string> mkZeroInit(const Type::Any &tpe) const;
  static std::string mslPtrSpace(const Term::Any &ptr);
  std::string mkTpe(const Type::Any &tpe);
  std::string mkArrayDecl(const Type::Any &element, const TypeSpace::Any &space, const std::string &name, const std::string &extent);
  std::string mkDecl(const Type::Any &tpe, const std::string &name);
  struct TypeSizeAlign {
    int64_t size;
    int64_t align;
  };
  struct LayoutMember {
    std::string name;
    Type::Any tpe;
    int64_t offset;
  };
  struct Layout {
    int64_t size;
    int64_t align;
    std::vector<LayoutMember> members;
  };
  TypeSizeAlign sizeAlignOf(const Type::Any &tpe, size_t depth) const;
  Layout layoutOf(const std::vector<std::pair<std::string, Type::Any>> &members, bool isUnion, size_t depth) const;
  int64_t memberOffset(const Type::Any &owner, const std::string &fieldName) const;
  std::string declaredExtent(int32_t extent) const;
  std::optional<std::string> mkArrayAliasDecl(const Type::Any &tpe, const Term::Any &source, const std::string &name);
  std::string reinterpretScalar(const std::string &value, const Type::Any &from, const Type::Any &to);
  std::string mkTerm(const Term::Any &term);
  std::string mkMslOpaque(const Term::Any &term);
  std::string workGroupCollective(const std::string &spec, const compiletime::GroupKind kind, const AtomicOp::Any &op,
                                  const Term::Any &value, const Type::Any &rtn);
  std::string mkExpr(const Expr::Any &expr);
  std::string mkStmt(const Stmt::Any &stmt);
  std::string mkFnProto(const Function &);
  std::string mkFn(const Function &, const std::string &proto, const std::vector<Stmt::Var> &localVars, const LocalUsage &usage);

public:
  explicit CSource(const Dialect &dialect, uint32_t workgroupMemoryBytes) : dialect(dialect), workgroupMemoryBytes(workgroupMemoryBytes) {}

  CompileResult compileProgram(const Program &, const compiletime::OptLevel &) override;
  std::vector<StructLayout> resolveLayouts(const std::vector<StructDef> &) override;
};

} // namespace polyregion::backend
