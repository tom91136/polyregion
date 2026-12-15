#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "aspartame/all.hpp"
#include "fmt/format.h"

#include "polyregion/polypackage_symbols.h"
#include "polyregion/polypass.h"

#include "generated/polypass_symbols.h"
#include "js_cache.h"
#include "js_engine.h"
#include <hermes/BCGen/HBC/BytecodeVersion.h>
#include <hermes/CompileJS.h>
#include <hermes/hermes.h>
#include <jsi/jsi.h>

using namespace aspartame;

namespace polyregion::polypass {

namespace jsi = facebook::jsi;
namespace fbhm = facebook::hermes;

namespace {

jsi::Function makeConsoleWrite(jsi::Runtime &rt, const char *name) {
  return jsi::Function::createFromHostFunction( //
      rt, jsi::PropNameID::forAscii(rt, name), 1, [](jsi::Runtime &r, const jsi::Value &, const jsi::Value *args, size_t n) {
        for (size_t i = 0; i < n; ++i) {
          if (i != 0) std::fputc(' ', stderr);
          std::fputs(args[i].toString(r).utf8(r).c_str(), stderr);
        }
        std::fputc('\n', stderr);
        return jsi::Value::undefined();
      });
}

class StringBuffer final : public jsi::Buffer {
public:
  explicit StringBuffer(std::string s) : s_(std::move(s)) {}
  [[nodiscard]] size_t size() const override { return s_.size(); }
  [[nodiscard]] const uint8_t *data() const override { return reinterpret_cast<const uint8_t *>(s_.data()); }

private:
  std::string s_;
};

class VectorBuffer final : public jsi::Buffer {
public:
  explicit VectorBuffer(Vector<uint8_t> v) : v_(std::move(v)) {}
  [[nodiscard]] size_t size() const override { return v_.size(); }
  [[nodiscard]] const uint8_t *data() const override { return v_.data(); }

private:
  Vector<uint8_t> v_;
};

String hermesCacheTag() { return fmt::format("hermes-bc{}-{}", hermes::hbc::BYTECODE_VERSION, hostArchTag()); }

String formatException(const jsi::JSError &e) {
  String out = e.getMessage();
  if (const auto &stack = e.getStack(); !stack.empty() && stack != "No stack") {
    out += "\n";
    out += stack;
  }
  return out;
}

struct HermesEngine final : JsEngine {
  std::unique_ptr<jsi::Runtime> runtime = fbhm::makeHermesRuntime();

  HermesEngine() {
    auto &rt = *runtime;
    const auto g = rt.global();
    const auto console = jsi::Object(rt);
    for (const char *m : {"log", "error", "warn", "info", "debug"})
      console.setProperty(rt, m, makeConsoleWrite(rt, m));
    g.setProperty(rt, "console", console);
  }

  jsi::Value getExport(jsi::Runtime &rt, const char *name) const {
    const auto exports = rt.global().getProperty(rt, "exports");
    if (!exports.isObject()) return jsi::Value::undefined();
    return exports.asObject(rt).getProperty(rt, name);
  }

  jsi::Value toUint8Array(jsi::Runtime &rt, const Vector<uint8_t> &input) const {
    const auto ctor = rt.global().getPropertyAsFunction(rt, "ArrayBuffer");
    const auto bufferValue = ctor.callAsConstructor(rt, {jsi::Value(static_cast<double>(input.size()))});
    const auto buffer = bufferValue.asObject(rt).getArrayBuffer(rt);
    if (!input.empty()) std::memcpy(buffer.data(rt), input.data(), input.size());
    const auto uint8Ctor = rt.global().getPropertyAsFunction(rt, "Uint8Array");
    return uint8Ctor.callAsConstructor(rt, {jsi::Value(rt, bufferValue)});
  }

  Vector<uint8_t> fromTypedArray(jsi::Runtime &rt, const jsi::Value &result, String &error, const std::string_view what) const {
    Vector<uint8_t> out;
    if (!result.isObject()) {
      error = fmt::format("{}: return value must be Uint8Array", what);
      return out;
    }
    const auto resultObject = result.asObject(rt);
    const auto resultBufferValue = resultObject.getProperty(rt, "buffer");
    if (!resultBufferValue.isObject() || !resultBufferValue.asObject(rt).isArrayBuffer(rt)) {
      error = fmt::format("{}: return value must be Uint8Array", what);
      return out;
    }
    const auto resultBuffer = resultBufferValue.asObject(rt).getArrayBuffer(rt);
    const auto offset = static_cast<size_t>(resultObject.getProperty(rt, "byteOffset").asNumber());
    const auto length = static_cast<size_t>(resultObject.getProperty(rt, "byteLength").asNumber());
    const auto capacity = resultBuffer.size(rt);
    if (offset > capacity || length > capacity - offset) {
      error = fmt::format("{}: typed-array bounds out of range", what);
      return out;
    }
    if (length > 0) {
      auto *base = resultBuffer.data(rt) + offset;
      out.assign(base, base + length);
    }
    return out;
  }

  String eval(const std::string_view source, const std::string_view moduleId) override {
    auto &rt = *runtime;
    try {
      rt.global().setProperty(rt, "exports", jsi::Object(rt));

      const auto tag = hermesCacheTag();

      if (auto cached = readJsCache(tag, source)) {
        try {
          const auto buf = std::make_shared<VectorBuffer>(std::move(*cached));
          const auto prepared = rt.prepareJavaScript(buf, String(moduleId));
          rt.evaluatePreparedJavaScript(prepared);
          return {};
        } catch (const jsi::JSError &) {
          // Cached HBC failed (corruption or intra-tag skew); recompile.
        }
      }

      std::string bc;
      if (!hermes::compileJS(String(source), String(moduleId), bc, /*optimize=*/true)) return "hermes::compileJS failed (syntax error)";
      writeJsCache(tag, source, reinterpret_cast<const uint8_t *>(bc.data()), bc.size());
      const auto buf = std::make_shared<StringBuffer>(std::move(bc));
      const auto prepared = rt.prepareJavaScript(buf, String(moduleId));
      rt.evaluatePreparedJavaScript(prepared);
      return {};
    } catch (const jsi::JSError &e) {
      return formatException(e);
    } catch (const std::exception &e) {
      return String("loadFromSource: ") + e.what();
    }
  }

  bool hasExport(const std::string_view name) const override {
    auto &rt = *runtime;
    return !getExport(rt, String(name).c_str()).isUndefined();
  }

  bool hasFunctionExport(const std::string_view name) const override {
    auto &rt = *runtime;
    const auto value = getExport(rt, String(name).c_str());
    return value.isObject() && value.asObject(rt).isFunction(rt);
  }

  Opt<int32_t> callInt(const std::string_view name, String &error) const override {
    auto &rt = *runtime;
    try {
      const String exportName(name);
      const auto fnVal = getExport(rt, exportName.c_str());
      if (!fnVal.isObject() || !fnVal.asObject(rt).isFunction(rt)) {
        error = fmt::format("PolyPass JS: exports.{} is not a function", name);
        return std::nullopt;
      }
      const auto value = fnVal.asObject(rt).asFunction(rt).call(rt);
      if (!value.isNumber()) {
        error = fmt::format("PolyPass JS: exports.{} returned a non-integer", name);
        return std::nullopt;
      }
      return static_cast<int32_t>(value.asNumber());
    } catch (const jsi::JSError &e) {
      error = formatException(e);
      return std::nullopt;
    } catch (const std::exception &e) {
      error = String("intExport: ") + e.what();
      return std::nullopt;
    }
  }

  Opt<String> callString(const std::string_view name, const int32_t arg, String &error) const override {
    auto &rt = *runtime;
    try {
      const String exportName(name);
      const auto fnVal = getExport(rt, exportName.c_str());
      if (!fnVal.isObject() || !fnVal.asObject(rt).isFunction(rt)) {
        error = fmt::format("PolyPass JS: exports.{} is not a function", name);
        return std::nullopt;
      }
      const auto result = fnVal.asObject(rt).asFunction(rt).call(rt, {jsi::Value(static_cast<double>(arg))});
      if (!result.isString()) return std::nullopt;
      return result.asString(rt).utf8(rt);
    } catch (const jsi::JSError &e) {
      error = formatException(e);
      return std::nullopt;
    } catch (const std::exception &e) {
      error = String("callString: ") + e.what();
      return std::nullopt;
    }
  }

  Vector<uint8_t> callBytes(const std::string_view name, const Vector<uint8_t> &input, String &error) override {
    auto &rt = *runtime;
    try {
      const String exportName(name);
      const auto fnValue = getExport(rt, exportName.c_str());
      if (!fnValue.isObject() || !fnValue.asObject(rt).isFunction(rt)) {
        error = fmt::format("PolyPass JS: exports.{} is not a function", name);
        return {};
      }
      const auto result = fnValue.asObject(rt).asFunction(rt).call(rt, {toUint8Array(rt, input)});
      return fromTypedArray(rt, result, error, name);
    } catch (const jsi::JSError &e) {
      error = formatException(e);
      return {};
    } catch (const std::exception &e) {
      error = String("bytesExport: ") + e.what();
      return {};
    }
  }

  Vector<uint8_t> callPasses(const Vector<String> &steps, const Vector<uint8_t> &programBytes, String &error) override {
    auto &rt = *runtime;
    try {
      const auto runFnVal = getExport(rt, abi::RunPasses);
      if (!runFnVal.isObject() || !runFnVal.asObject(rt).isFunction(rt)) {
        error = fmt::format("PolyPass JS: exports.{} is not a function", abi::RunPasses);
        return {};
      }
      const auto runFn = runFnVal.asObject(rt).asFunction(rt);

      auto stepsArr = jsi::Array(rt, steps.size());
      steps                                              //
          | zip_with_index<size_t>()                     //
          | for_each([&](const auto &s, const auto &i) { //
              stepsArr.setValueAtIndex(rt, i, jsi::String::createFromUtf8(rt, s));
            });

      const auto result = runFn.call(rt, {jsi::Value(rt, stepsArr), toUint8Array(rt, programBytes)});
      return fromTypedArray(rt, result, error, abi::RunPasses);
    } catch (const jsi::JSError &e) {
      error = formatException(e);
      return {};
    } catch (const std::exception &e) {
      error = String("runPasses: ") + e.what();
      return {};
    }
  }
};

} // namespace

std::unique_ptr<JsEngine> makeJsEngine() { return std::make_unique<HermesEngine>(); }

} // namespace polyregion::polypass
