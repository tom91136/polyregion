#pragma once

#include <cstdint>
#include <vector>

#include "runtime.h"

namespace polyregion::invoke::object {

void ffiInvoke(const char *prefix, uint64_t symbolAddress, const std::vector<Type> &types, std::vector<void *> &args);

} // namespace polyregion::invoke::object
