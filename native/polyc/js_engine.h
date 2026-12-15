#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include "polyregion/aliases.h"

namespace polyregion::polypass {

class JsEngine {
public:
  virtual ~JsEngine() = default;

  virtual String eval(std::string_view source, std::string_view moduleId) = 0;
  [[nodiscard]] virtual bool hasExport(std::string_view name) const = 0;
  [[nodiscard]] virtual bool hasFunctionExport(std::string_view name) const = 0;
  [[nodiscard]] virtual Opt<int32_t> callInt(std::string_view name, String &error) const = 0;
  [[nodiscard]] virtual Opt<String> callString(std::string_view name, int32_t arg, String &error) const = 0;
  virtual Vector<uint8_t> callBytes(std::string_view name, const Vector<uint8_t> &input, String &error) = 0;
  virtual Vector<uint8_t> callPasses(const Vector<String> &steps, const Vector<uint8_t> &programBytes, String &error) = 0;
};

std::unique_ptr<JsEngine> makeJsEngine();

} // namespace polyregion::polypass
