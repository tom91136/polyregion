#pragma once

#include <functional>
#include <memory>
#include <unordered_map>
#include <utility>

#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"

#include "ast.h"
#include "backend.h"
#include "llvmc.h"

namespace polyregion::backend {

using namespace polyregion::polyast;

class LLVMBackend final : public Backend {
public:
  static constexpr bool isCpuTarget(const compiletime::Target t) {
    return t == compiletime::Target::Object_LLVM_HOST || t == compiletime::Target::Object_LLVM_x86_64
           || t == compiletime::Target::Object_LLVM_AArch64 || t == compiletime::Target::Object_LLVM_ARM;
  }
  struct Options {
    compiletime::Target target;
    std::string arch;
    bool emitBitcode = false;
    uint32_t workgroupMemoryBytes = 32768;
    bool spirvVersion13 = false;
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::string triple = {};
    // lazy, and invalidated by hand when a field that feeds the triple changes
    mutable Opt<llvmc::TargetInfo> targetInfoCache = {};
    [[nodiscard]] llvmc::TargetInfo targetInfo() const;
  };

  Options options;
  explicit LLVMBackend(Options options);
  [[nodiscard]] std::vector<StructLayout> resolveLayouts(const std::vector<StructDef> &structs) override;
  [[nodiscard]] CompileResult compileProgram(const Program &program, const compiletime::OptLevel &opt) override;
};

// C/LLVM identifier normalisation for non-entry functions.
[[nodiscard]] std::string normaliseSymbol(const Sym &sym);

namespace details {

using ValPtr = llvm::Value *;
using ValPtrFn2 = std::function<ValPtr(ValPtr, ValPtr)>;
using ValPtrFn1 = std::function<ValPtr(ValPtr)>;
using AnyType = Type::Any;
using AnyExpr = Expr::Any;
using AnyTerm = Term::Any;

// numeric kind for atomic/collective op lowering: float vs integer, and (for integers) signed vs unsigned
struct NumericKind {
  bool isFloat, isSigned;
};
[[nodiscard]] NumericKind classifyNumeric(const AnyType &tpe);

struct StructInfo {
  StructDef def;
  StructLayout layout;
  llvm::StructType *tpe;
  Map<std::string, size_t> memberIndices;
  // an LDS/shared union whose members are reused storage (not type-punned) laid out sequentially like a struct;
  // set for Local-space unions to keep the AMDGPU O3 memory optimiser from miscompiling the type-punned overlay
  bool deAliased = false;
};

enum AddrSpace : unsigned { Default = 0, CrossWorkgroup = 1, Workgroup = 3, Generic = 4, Private = 5 };

struct TargetedContext {
  using AS = unsigned int;
  LLVMBackend::Options options;
  llvm::DataLayout dataLayout;
  llvm::LLVMContext actual;
  AS AllocaAS = 0, GlobalAS = 0, LocalAS = 0, GenericAS = 0, ConstantAS = 0;
  // SPIR-V Kernel mode: gates type-lowering workarounds (no zero-length array types in struct bodies).
  bool spirvKernel = false;
  explicit TargetedContext(const LLVMBackend::Options &options);

  [[nodiscard]] llvm::Type *i32Ty();
  [[nodiscard]] llvm::Type *i64Ty();
  [[nodiscard]] bool isSpirv() const {
    return options.target == compiletime::Target::Object_LLVM_SPIRV32_Kernel
           || options.target == compiletime::Target::Object_LLVM_SPIRV64_Kernel
           || options.target == compiletime::Target::Object_LLVM_SPIRV_GLCompute;
  }
  [[nodiscard]] bool isSpirvKernel() const {
    return options.target == compiletime::Target::Object_LLVM_SPIRV32_Kernel
           || options.target == compiletime::Target::Object_LLVM_SPIRV64_Kernel;
  }
  [[nodiscard]] bool isVulkan() const { return options.target == compiletime::Target::Object_LLVM_SPIRV_GLCompute; }
  [[nodiscard]] bool isNVPTX() const { return options.target == compiletime::Target::Object_LLVM_NVPTX64; }
  [[nodiscard]] bool isAMDGPU() const { return options.target == compiletime::Target::Object_LLVM_AMDGCN; }

  [[nodiscard]] AS addressSpace(const TypeSpace::Any &s) const;
  [[nodiscard]] AS addressSpaceForKernelArg(const TypeSpace::Any &s) const;
  [[nodiscard]] llvm::PointerType *loadedPtrTy(llvm::IRBuilder<> &B, const TypeSpace::Any &space) const;
  [[nodiscard]] ValPtr allocaAS(llvm::IRBuilder<> &B, llvm::Type *ty, unsigned int AS, const std::string &key) const;
  [[nodiscard]] ValPtr sizeOf(llvm::IRBuilder<> &B, llvm::Type *ptrTpe);
  [[nodiscard]] llvm::Type *resolveType(const AnyType &tpe, const Map<std::string, StructInfo> &structs, bool functionBoundary = false,
                                        bool kernelEntryArg = false);
  // isDiscontinuityName flags the members a de-aliased union separates out; the layout engine itself carries no
  // vendor knowledge (llvm.cpp supplies the rocPRIM predicate)
  [[nodiscard]] Map<std::string, StructInfo> resolveLayouts(const std::vector<StructDef> &structs,
                                                            const Set<std::string> &deAliasedUnions = {},
                                                            const std::function<bool(const std::string &)> &isDiscontinuityName = {});
};

struct CodeGen;

struct PointerModel {
  virtual ValPtr selectPtr(CodeGen &gen, const Term::Select &select) = 0;
  virtual void copyAggregate(CodeGen &gen, ValPtr dst, ValPtr src, const AnyType &tpe) = 0;
  virtual void zeroAggregate(CodeGen &gen, ValPtr dst, const AnyType &tpe) = 0;
  virtual ValPtr indexVal(CodeGen &gen, const Expr::Index &index, const std::string &key) = 0;
  virtual ValPtr refToVal(CodeGen &gen, const Expr::RefTo &refTo, const std::string &key) = 0;
  virtual void storeUpdate(CodeGen &gen, const Term::Select &lhs, const Term::Any &idx, const Term::Any &value) = 0;
  virtual std::optional<ValPtr> termSelectVal(CodeGen &gen, const Term::Select &select) { return std::nullopt; }
  virtual llvm::Type *localAllocType(CodeGen &gen, const AnyType &nameTpe, llvm::Type *tpe) { return tpe; }
  virtual std::optional<ValPtr> allocateLocalArray(CodeGen &gen, const std::string &symbol, const AnyType &nameTpe, llvm::Type *allocTy) {
    return std::nullopt;
  }
  virtual bool defineLocalString(CodeGen &gen, const std::string &symbol, const std::string &bytes, const AnyType &elemTpe) {
    return false;
  }
  virtual void reset() {}
  virtual bool bindEntryArgs(llvm::Function &fn, const std::vector<Arg> &argsNoUnit, const Function &source) { return false; }
  virtual ~PointerModel() = default;
};

struct TargetCodeGen {
  virtual void configureFn(CodeGen &gen, llvm::Function &fn, const Function &source) = 0;
  virtual ValPtr mkSpecVal(CodeGen &gen, const Expr::SpecOp &op) = 0;
  virtual ValPtr mkMathVal(CodeGen &gen, const Expr::MathOp &op) = 0;
  virtual ValPtr isNaN(CodeGen &gen, llvm::Value *from);
  // Lanes entering a loop together that the target must explicitly reconverge at its exit, or null.
  virtual llvm::Value *loopLanes(CodeGen &gen) { return nullptr; }
  virtual void reconvergeLoopExit(CodeGen &gen, llvm::Value *lanes) {}
  virtual void postProcessModule(CodeGen &gen) {}
  virtual ~TargetCodeGen();
  static std::unique_ptr<TargetCodeGen> from(compiletime::Target target);
};

struct CodeGen {

  enum class BlockKind : uint8_t { Terminal, Normal };

  struct WhileCtx {
    llvm::BasicBlock *exit, *cont;
  };

  TargetedContext C;
  std::unique_ptr<TargetCodeGen> targetCodeGen;
  llvm::IRBuilder<> B;
  llvm::Module M;

  Map<std::string, Pair<AnyType, llvm::Value *>> stackVarPtrs;
  Map<std::string, StructInfo> structTypes;
  // LDS reuse-union names de-aliased for this program (AMDGPU only, budget-capped); reused by the metadata pass
  Set<std::string> deAliasedUnions;
  Map<Signature, llvm::Function *> functions;
  Map<Signature, llvm::Function *> externalFunctions;
  std::unique_ptr<PointerModel> ptrModel;
  // Out-pointer for sret-transformed bodies; `Stmt::Return` writes through it. Reset per body.
  llvm::Value *currentSretParam = nullptr;
  // SPIR-V kernels share one module workgroup arena; size it before emitting any body from the maximum
  // fixed Local storage reachable by an entry point, so emission order cannot change the ABI.
  uint64_t sharedStaticLocalBytes = 0;
  uint64_t sharedDynamicLocalBytes = 0;
  uint64_t hostLocalCursor = 0;
  // logical SPIR-V cannot reinterpret one byte arena, so each element type gets its own share of it
  Set<Type::Any> sharedDynamicLocalTypes;

  // XXX SPIR-V Kernel only: byte arithmetic + memcpy works around Intel IGC's mis-routing of
  // `OpInBoundsPtrAccessChain` with `OpConstantNull` element. Logical SPIR-V (GLCompute) runs
  // SPIRVLegalizePointerCast which can't legalise inttoptr/ptrtoint; force GEP there.
  [[nodiscard]] bool spirvStructByMemcpy() const { return C.isSpirvKernel(); }
  // structs travel by pointer on every SPIR-V target (no legalisable aggregate load)
  [[nodiscard]] bool structByPtr() const { return spirvStructByMemcpy() || C.isVulkan(); }
  // Bool1 and Unit0 are i1 in SSA and a byte in memory on SPIR-V; all stores and loads use this mapping.
  [[nodiscard]] llvm::Type *boolMemoryType();
  [[nodiscard]] llvm::Value *asMemoryValue(llvm::Value *value, llvm::Type *slotTy);
  void copyStruct(llvm::Value *dst, llvm::Value *src, const AnyType &tpe);
  void zeroStruct(llvm::Value *dst, const AnyType &tpe);

  explicit CodeGen(const LLVMBackend::Options &options, const std::string &moduleName);
  ~CodeGen();

  [[nodiscard]] llvm::Type *resolveType(const AnyType &tpe, bool functionBoundary = false, bool kernelEntryArg = false);
  [[nodiscard]] llvm::Function *resolveExtFn(const AnyType &rtn, const std::string &name, const std::vector<AnyType> &args);

  [[nodiscard]] llvm::Value *byteOffsetPtr(llvm::Value *base, llvm::Value *byteOff, const std::string &name);
  [[nodiscard]] llvm::Value *i64Index(const Term::Any &idx);
  // signed/unsigned int mismatch shares one LLVM integer slot, so the store/compare is bit-identical
  // lower a term to an i1 predicate (already-i1 passes through, otherwise `!= 0`)
  [[nodiscard]] ValPtr toI1(const AnyTerm &p);

  [[nodiscard]] ValPtr extFn1(const std::string &name, const AnyType &rtn, const AnyTerm &arg);
  [[nodiscard]] ValPtr extFn2(const std::string &name, const AnyType &rtn, const AnyTerm &lhs, const AnyTerm &rhs);
  [[nodiscard]] ValPtr invokeMalloc(ValPtr size);
  [[nodiscard]] ValPtr intr0(llvm::Intrinsic::ID id);
  [[nodiscard]] ValPtr intr1(llvm::Intrinsic::ID id, const AnyType &overload, const AnyTerm &arg);
  [[nodiscard]] ValPtr intr2(llvm::Intrinsic::ID id, const AnyType &overload, const AnyTerm &lhs, const AnyTerm &rhs);
  [[nodiscard]] ValPtr intr3(llvm::Intrinsic::ID id, const AnyType &overload, const AnyTerm &x, const AnyTerm &y, const AnyTerm &z);
  [[nodiscard]] ValPtr intrAbs(const AnyType &overload, const AnyTerm &arg);

  [[nodiscard]] ValPtr findStackVar(const Named &named);
  [[nodiscard]] ValPtr mkSelectPtr(const Term::Select &select);

  [[nodiscard]] ValPtr mkTermVal(const Term::Any &term, const std::string &key = "");
  [[nodiscard]] ValPtr mkExprVal(const Expr::Any &expr, const std::string &key = "");
  [[nodiscard]] BlockKind mkStmt(const Stmt::Any &stmt, llvm::Function &fn, const Opt<WhileCtx> &whileCtx = {});
  [[nodiscard]] BlockKind emitBody(const Vector<Stmt::Any> &body, llvm::Function &fn, const Opt<WhileCtx> &whileCtx = {});

  [[nodiscard]] ValPtr unaryExpr(const AnyExpr &expr, const AnyTerm &l, const AnyType &rtn, const ValPtrFn1 &fn);
  [[nodiscard]] ValPtr binaryExpr(const AnyExpr &expr, const AnyTerm &l, const AnyTerm &r, const AnyType &rtn, const ValPtrFn2 &fn);

  [[nodiscard]] ValPtr unaryNumOp(const AnyExpr &expr, const AnyTerm &arg, const AnyType &rtn, const ValPtrFn1 &integralFn,
                                  const ValPtrFn1 &fractionalFn);
  [[nodiscard]] ValPtr binaryNumOp(const AnyExpr &expr, const AnyTerm &l, const AnyTerm &r, const AnyType &rtn, const ValPtrFn2 &integralFn,
                                   const ValPtrFn2 &fractionalFn);

  [[nodiscard]] ValPtr mkSignumVal(const AnyExpr &expr, const AnyTerm &x, const AnyType &tpe);

  // shared atomic lowering; the target handler supplies the syncscope string for the memory scope
  [[nodiscard]] ValPtr mkAtomicRMW(const polyast::Spec::GpuAtomicRMW &op, const std::string &scope);
  [[nodiscard]] ValPtr mkAtomicCAS(const polyast::Spec::GpuAtomicCAS &op, const std::string &scope);
  [[nodiscard]] ValPtr packAggregate(ValPtr value, llvm::Type *type, llvm::Align alignment, const std::string &name);
  [[nodiscard]] ValPtr mkVolatileLoad(const polyast::Spec::GpuVolatileLoad &op);
  [[nodiscard]] ValPtr mkVolatileStore(const polyast::Spec::GpuVolatileStore &op);

  // per-word i32 staging shared by the warp/wave shuffle lowerings: stage `srcVal` (or a pointer to it) into
  // `words` i32 words backed by `bufTy`, transform each word via `perWord`, reload the result as `valTy`
  [[nodiscard]] ValPtr shuffleStage(llvm::Type *valTy, llvm::Type *bufTy, uint64_t words, ValPtr srcVal, const std::string &tag,
                                    const std::function<ValPtr(ValPtr)> &perWord);

  // rawLocalUnions is localReuseUnionsRaw(program), computed once per compile by compileProgram
  std::string transform(const Program &program, const Set<std::string> &rawLocalUnions);
};

enum class ShuffleKind { Down, Up, Xor, Index };

Pair<ValPtr, ValPtr> segmentLaneRange(CodeGen &cg, ShuffleKind kind, ValPtr lane, ValPtr arg, ValPtr clamp);

// lanes a requested mask allows: the 0xFFFFFFFF sentinel means the active set, any other value intersects it
ValPtr effectiveMask(CodeGen &cg, ValPtr requested, ValPtr active);

ValPtr maskBit(CodeGen &cg, ValPtr mask, ValPtr lane);

ValPtr maskMember(CodeGen &cg, ValPtr requested, ValPtr active, ValPtr lane);

ValPtr selectDim(CodeGen &cg, const AnyTerm &dim, ValPtr d0, ValPtr d1, ValPtr d2);

template <typename Unary, typename Binary, typename AbsFractional>
ValPtr mkExternMathVal(CodeGen &cg, const Expr::MathOp &expr, //
                       const Unary &unary, const Binary &binary, const AbsFractional &absFractional) {
  return expr.op.match_total(             //
      [&](const Math::Abs &v) -> ValPtr { //
        return cg.unaryNumOp(
            expr, v.x, v.tpe,                                                                    //
            [&](auto) { return cg.intrAbs(v.tpe, v.x); },                                        //
            [&](auto) { return absFractional(v.tpe, v.x); });                                    //
      },                                                                                         //
      [&](const Math::Sin &v) -> ValPtr { return unary("sin", v.tpe, v.x); },                    //
      [&](const Math::Cos &v) -> ValPtr { return unary("cos", v.tpe, v.x); },                    //
      [&](const Math::Tan &v) -> ValPtr { return unary("tan", v.tpe, v.x); },                    //
      [&](const Math::Asin &v) -> ValPtr { return unary("asin", v.tpe, v.x); },                  //
      [&](const Math::Acos &v) -> ValPtr { return unary("acos", v.tpe, v.x); },                  //
      [&](const Math::Atan &v) -> ValPtr { return unary("atan", v.tpe, v.x); },                  //
      [&](const Math::Sinh &v) -> ValPtr { return unary("sinh", v.tpe, v.x); },                  //
      [&](const Math::Cosh &v) -> ValPtr { return unary("cosh", v.tpe, v.x); },                  //
      [&](const Math::Tanh &v) -> ValPtr { return unary("tanh", v.tpe, v.x); },                  //
      [&](const Math::Signum &v) -> ValPtr { return cg.mkSignumVal(expr, v.x, v.tpe); },         //
      [&](const Math::Round &v) -> ValPtr {                                                      //
        if (v.tpe.is<Type::Float16>() || v.tpe.is<Type::Float32>() || v.tpe.is<Type::Float64>()) //
          return unary("round", v.tpe, v.x);                                                     //
        return cg.B.CreateFPToSI(unary("round", v.x.tpe(), v.x), cg.resolveType(v.tpe));         //
      },                                                                                         //
      [&](const Math::Ceil &v) -> ValPtr { return unary("ceil", v.tpe, v.x); },                  //
      [&](const Math::Floor &v) -> ValPtr { return unary("floor", v.tpe, v.x); },                //
      [&](const Math::Rint &v) -> ValPtr { return unary("rint", v.tpe, v.x); },                  //
      [&](const Math::Sqrt &v) -> ValPtr { return unary("sqrt", v.tpe, v.x); },                  //
      [&](const Math::Cbrt &v) -> ValPtr { return unary("cbrt", v.tpe, v.x); },                  //
      [&](const Math::Exp &v) -> ValPtr { return unary("exp", v.tpe, v.x); },                    //
      [&](const Math::Expm1 &v) -> ValPtr { return unary("expm1", v.tpe, v.x); },                //
      [&](const Math::Log &v) -> ValPtr { return unary("log", v.tpe, v.x); },                    //
      [&](const Math::Log1p &v) -> ValPtr { return unary("log1p", v.tpe, v.x); },                //
      [&](const Math::Log10 &v) -> ValPtr { return unary("log10", v.tpe, v.x); },                //
      [&](const Math::Pow &v) -> ValPtr { return binary("pow", v.tpe, v.x, v.y); },              //
      [&](const Math::Atan2 &v) -> ValPtr { return binary("atan2", v.tpe, v.x, v.y); },          //
      [&](const Math::Hypot &v) -> ValPtr { return binary("hypot", v.tpe, v.x, v.y); },          //
      [&](const Math::Fma &v) -> ValPtr { return cg.intr3(llvm::Intrinsic::fma, v.tpe, v.x, v.y, v.z); });
}

} // namespace details

} // namespace polyregion::backend
