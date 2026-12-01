#include "polyinvoke/ffi_invoke.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "magic_enum/magic_enum.hpp"

// keep last: libffi pollutes the global namespace with macros
#include "ffi_wrapped.h"

using namespace polyregion;
using namespace polyregion::invoke;

void polyregion::invoke::object::ffiInvoke(const char *prefix, uint64_t symbolAddress, const std::vector<Type> &types,
                                           std::vector<void *> &args) {
  const auto toFFITpe = [prefix](const Type &tpe) -> ffi_type * {
    switch (tpe) {
      case Type::Bool1:
      case Type::IntS8: return &ffi_type_sint8;
      case Type::IntU8: return &ffi_type_uint8;
      case Type::IntU16: return &ffi_type_uint16;
      case Type::IntS16: return &ffi_type_sint16;
      case Type::IntU32: return &ffi_type_uint32;
      case Type::IntS32: return &ffi_type_sint32;
      case Type::IntU64: return &ffi_type_uint64;
      case Type::IntS64: return &ffi_type_sint64;
      case Type::Float16:
      case Type::Float32: return &ffi_type_float;
      case Type::Float64: return &ffi_type_double;
      case Type::Ptr: return &ffi_type_pointer;
      case Type::Void: return &ffi_type_void;
      case Type::Scratch: break;
    }
    POLYINVOKE_FATAL(prefix, "Illegal ffi type: %s", magic_enum::enum_name(tpe).data());
  };
  if (types.size() != args.size()) POLYINVOKE_FATAL(prefix, "types size (%zu) != args size (%zu)", types.size(), args.size());

  // skip stripped Unit0/Nothing params; ffi_type_void as a param misaligns Win x64
  std::vector<ffi_type *> ffiParamTypes;
  std::vector<void *> ffiParamArgs;
  std::vector<uint64_t> argSlots(args.size());
  ffiParamTypes.reserve(args.size());
  ffiParamArgs.reserve(args.size());
  for (size_t i = 0; i + 1 < types.size(); ++i) {
    if (types[i] == Type::Void) continue;
    ffiParamTypes.push_back(toFFITpe(types[i]));
    std::memcpy(&argSlots[i], args[i], byteOfType(types[i]));
    ffiParamArgs.push_back(&argSlots[i]);
  }
  ffi_type *returnFfiTpe = toFFITpe(types.back());
  union {
    ffi_arg word;
    uint64_t wide;
  } retSlot{};
  ffi_cif cif{};
  const ffi_status status =
      ffi_prep_cif(&cif, FFI_DEFAULT_ABI, static_cast<unsigned>(ffiParamTypes.size()), returnFfiTpe, ffiParamTypes.data());
  switch (status) {
    case FFI_OK:
      ffi_call(&cif, FFI_FN(symbolAddress), &retSlot, ffiParamArgs.data());
      switch (const auto dst = static_cast<char *>(args.back()); types.back()) {
        case Type::Bool1:
        case Type::IntS8:
        case Type::IntU8:
        case Type::IntU16:
        case Type::IntS16:
        case Type::IntU32:
        case Type::IntS32:
        case Type::IntU64:
        case Type::IntS64: {
          const size_t width = byteOfType(types.back());
          runtime::writeSlot(dst, width <= sizeof(ffi_arg) ? retSlot.word : retSlot.wide, width);
          break;
        }
        case Type::Float16:
        case Type::Float32:
        case Type::Float64:
        case Type::Ptr: std::memcpy(dst, &retSlot, byteOfType(types.back())); break;
        case Type::Void:
        case Type::Scratch: break;
      }
      break;
    case FFI_BAD_TYPEDEF: POLYINVOKE_FATAL(prefix, "ffi_prep_cif: FFI_BAD_TYPEDEF (%d)", status);
    case FFI_BAD_ABI: POLYINVOKE_FATAL(prefix, "ffi_prep_cif: FFI_BAD_ABI (%d)", status);
    default: POLYINVOKE_FATAL(prefix, "ffi_prep_cif: unknown error (%d)", status);
  }
}
