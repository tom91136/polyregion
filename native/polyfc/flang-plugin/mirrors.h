#pragma once

#include "flang/Optimizer/Dialect/FIROps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"

#include "polyregion/types.h"

#include "mlir_utils.h"

namespace polyregion::polyfc {

using namespace mlir;

struct CharStarMirror final : AggregateMirror<1, CharStarMirror> {
  Field<LLVM::LLVMPointerType, 0> ptr;
  explicit CharStarMirror(ModuleOp &M);
  const char *typeName() const override;
  auto fields() const { return std::tie(ptr); }
};

struct AggregateMemberMirror final : AggregateMirror<8, AggregateMemberMirror> {
  Field<LLVM::LLVMPointerType, 0> name;
  Field<IntegerType, 1> offsetInBytes;
  Field<IntegerType, 2> sizeInBytes;
  Field<IntegerType, 3> ptrIndirection;
  Field<IntegerType, 4> componentSize;
  Field<LLVM::LLVMPointerType, 5> type;
  Field<IntegerType, 6> readOnly;
  Field<LLVM::LLVMPointerType, 7> resolvePtrSizeInBytes;

  explicit AggregateMemberMirror(ModuleOp &M);
  const char *typeName() const override;
  auto fields() const {
    return std::tie(name, offsetInBytes, sizeInBytes, ptrIndirection, componentSize, type, readOnly, resolvePtrSizeInBytes);
  }
};

struct TypeLayoutMirror final : AggregateMirror<11, TypeLayoutMirror> {
  Field<LLVM::LLVMPointerType, 0> name;
  Field<IntegerType, 1> sizeInBytes;
  Field<IntegerType, 2> alignmentInBytes;
  Field<IntegerType, 3> attrs;
  Field<IntegerType, 4> memberCount;
  Field<LLVM::LLVMPointerType, 5> members;
  Field<IntegerType, 6> tagWidthInBytes;
  Field<IntegerType, 7> tagOffsetInBytes;
  Field<IntegerType, 8> tagMask;
  Field<IntegerType, 9> tagValue;
  Field<IntegerType, 10> tagTest;
  explicit TypeLayoutMirror(ModuleOp &M);
  const char *typeName() const override;
  auto fields() const {
    return std::tie(name, sizeInBytes, alignmentInBytes, attrs, memberCount, members, tagWidthInBytes, tagOffsetInBytes, tagMask, tagValue,
                    tagTest);
  }
};

struct KernelObjectMirror final : AggregateMirror<12, KernelObjectMirror> {
  Field<IntegerType, 0> kind;
  Field<IntegerType, 1> format;
  Field<IntegerType, 2> featureCount;
  Field<LLVM::LLVMPointerType, 3> features;
  Field<IntegerType, 4> imageLength;
  Field<LLVM::LLVMPointerType, 5> image;
  Field<IntegerType, 6> target;
  Field<LLVM::LLVMPointerType, 7> arch;
  Field<LLVM::LLVMPointerType, 8> pipelineSpec;
  Field<IntegerType, 9> opt;
  Field<IntegerType, 10> programLength;
  Field<LLVM::LLVMPointerType, 11> program;
  explicit KernelObjectMirror(ModuleOp &M);
  const char *typeName() const override;
  auto fields() const {
    return std::tie(kind, format, featureCount, features, imageLength, image, target, arch, pipelineSpec, opt, programLength, program);
  }
};

struct KernelBundleMirror final : AggregateMirror<static_cast<size_t>(runtime::KernelBundleField::Count), KernelBundleMirror> {
  using F = runtime::KernelBundleField;
  template <typename T, F Id> using BundleField = Field<T, static_cast<size_t>(Id)>;
  BundleField<LLVM::LLVMPointerType, F::ModuleName> moduleName;
  BundleField<IntegerType, F::ObjectCount> objectCount;
  BundleField<LLVM::LLVMPointerType, F::Objects> objects;
  BundleField<IntegerType, F::StructCount> structCount;
  BundleField<LLVM::LLVMPointerType, F::Structs> structs;
  BundleField<IntegerType, F::InterfaceLayoutIdx> interfaceLayoutIdx;
  BundleField<LLVM::LLVMPointerType, F::Metadata> metadata;
  BundleField<LLVM::LLVMPointerType, F::MirrorId> mirrorId;
  BundleField<LLVM::LLVMPointerType, F::Prelude> prelude;
  BundleField<LLVM::LLVMPointerType, F::Postlude> postlude;
  BundleField<IntegerType, F::Asserts> asserts;
  explicit KernelBundleMirror(ModuleOp &M);
  const char *typeName() const override;
  auto fields() const {
    return std::tie(moduleName, objectCount, objects, structCount, structs, interfaceLayoutIdx, metadata, mirrorId, prelude, postlude,
                    asserts);
  }
};

struct FReductionMirror final : AggregateMirror<3, FReductionMirror> {
  Field<IntegerType, 0> kind;
  Field<IntegerType, 1> type;
  Field<LLVM::LLVMPointerType, 2> dest;
  explicit FReductionMirror(ModuleOp &M);
  const char *typeName() const override;
  auto fields() const { return std::tie(kind, type, dest); }
};

class PolyDCOMirror {
  OpBuilder TLB;
  LLVM::LLVMPointerType ptrTy;
  LLVM::LLVMVoidType voidTy;
  LLVM::LLVMFuncOp recordFn, releaseFn, recordBoxFn, releaseBoxFn, debugLayoutFn, isPlatformKindFn, dispatchFn, hostFallbackFn;

  Value valueOf(OpBuilder &B, runtime::PlatformKind kind);

  Value convertIfNeeded(OpBuilder &B, Value value, Type required);

public:
  explicit PolyDCOMirror(ModuleOp &m) //
      ;

  void record(OpBuilder &B, Value ptr, Value sizeInBytes);

  void release(OpBuilder &B, Value ptr);

  void recordBox(OpBuilder &B, Value boxRef);

  void releaseBox(OpBuilder &B, Value boxRef);

  Value isPlatformKind(OpBuilder &B, runtime::PlatformKind kind);

  void hostFallback(OpBuilder &B);

  Value dispatch(OpBuilder &B, Value lowerBound, Value upperBound, Value step, //
                 runtime::PlatformKind kind,                                   //
                 Value bundle,                                                 //
                 Value reductionsCount, Value reductions,                      //
                 Value captures);
};

} // namespace polyregion::polyfc
