// AUTO-GENERATED from PolyAST.Enums via polyregion.ast.CodeGen. DO NOT EDIT.
#pragma once

#include <cstdint>

#include "polyregion/export.h"

namespace polyregion::invoke {

enum class POLYREGION_EXPORT Backend : uint8_t {
  CUDA = 0,
  HIP = 1,
  HSA = 2,
  OpenCL = 3,
  Vulkan = 4,
  Metal = 5,
  SharedObject = 6,
  RelocatableObject = 7,
  LevelZero = 8,
};

enum class Access : uint8_t {
  RW = 1,
  RO = 2,
  WO = 3,
};

enum class POLYREGION_EXPORT AssertCode : uint32_t {
  Error = 1330795077,
  Assert = 1414681409,
  RecursionLimit = 1296649298,
  Exception = 1346590789,
  Arithmetic = 1414091329,
  JvmException = 1129858378,
  Runtime = 1297370706,
  Allocation = 1129073729,
};

} // namespace polyregion::invoke

namespace polyregion::compiletime {

enum class POLYREGION_EXPORT Target : uint8_t {
  Object_LLVM_HOST = 10,
  Object_LLVM_x86_64 = 11,
  Object_LLVM_AArch64 = 12,
  Object_LLVM_ARM = 13,
  Object_LLVM_NVPTX64 = 20,
  Object_LLVM_AMDGCN = 21,
  Object_LLVM_SPIRV32_Kernel = 22,
  Object_LLVM_SPIRV64_Kernel = 23,
  Object_LLVM_SPIRV_GLCompute = 24,
  Source_C_C11 = 30,
  Source_C_OpenCL1_1 = 31,
  Source_C_Metal1_0 = 32,
  Source_C_OpenCL2_0 = 33,
};

enum class POLYREGION_EXPORT OptLevel : uint8_t {
  O0 = 10,
  O1 = 11,
  O2 = 12,
  O3 = 13,
  Ofast = 14,
};

} // namespace polyregion::compiletime

namespace polyregion::runtime {

enum class POLYREGION_EXPORT Type : uint8_t {
  Void = 1,
  Bool1 = 2,
  IntU8 = 3,
  IntU16 = 4,
  IntU32 = 5,
  IntU64 = 6,
  IntS8 = 7,
  IntS16 = 8,
  IntS32 = 9,
  IntS64 = 10,
  Float16 = 11,
  Float32 = 12,
  Float64 = 13,
  Ptr = 14,
  Scratch = 15,
};

enum class POLYREGION_EXPORT MirrorKind : uint8_t {
  None = 0,
  Capture = 1,
  Aggregate = 2,
  Pointer = 3,
  ReadOnlyPointer = 4,
  InAggregate = 5,
};

enum class POLYREGION_EXPORT PlatformKind : uint8_t {
  HostThreaded = 1,
  Managed = 2,
};

enum class POLYREGION_EXPORT ModuleFormat : uint8_t {
  Source = 1,
  Object = 2,
  DSO = 3,
  PTX = 4,
  HSACO = 5,
  SPIRV_Kernel = 6,
  SPIRV_GLCompute = 7,
};

enum class POLYREGION_EXPORT LoadOutcome : uint8_t {
  Loaded = 0,
  Format = 1,
  Lacks = 2,
  Unprepared = 3,
  NoDevice = 4,
};

} // namespace polyregion::runtime
