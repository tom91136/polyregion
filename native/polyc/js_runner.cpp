#include "js_runner.h"

#include <unordered_map>
#include <utility>

#include "aspartame/all.hpp"
#include "fmt/format.h"

#include "polyregion/io.hpp"
#include "polyregion/polypackage_symbols.h"
#include "polyregion/polypass.h"

#include "generated/polypass_symbols.h"
#include "js_engine.h"

namespace polyregion::polypass {

using namespace aspartame;

struct JsPassRunner::Impl {
  std::string path;
  std::string tag;
  std::unique_ptr<JsEngine> engine;
  Vector<String> names;
  std::unordered_map<String, String> descrs;
  bool loaded = false;

  String enumeratePasses();
};

String JsPassRunner::Impl::enumeratePasses() {
  auto &engine = *this->engine;
  const bool anyPass = engine.hasExport(abi::AbiVersion) || engine.hasExport(abi::PassCount) || engine.hasExport(abi::PassName)
                       || engine.hasExport(abi::PassDescr) || engine.hasExport(abi::RunPasses);
  const bool completePass = engine.hasFunctionExport(abi::AbiVersion) && engine.hasFunctionExport(abi::PassCount)
                            && engine.hasFunctionExport(abi::PassName) && engine.hasFunctionExport(abi::RunPasses);
  const bool anyPackage = engine.hasExport(polypackage::abi::AbiVersion) || engine.hasExport(polypackage::abi::LinkPackage)
                          || engine.hasExport(polypackage::abi::LinkProgram) || engine.hasExport(polypackage::abi::SelectImplementations);
  const bool completePackage =
      engine.hasFunctionExport(polypackage::abi::AbiVersion) && engine.hasFunctionExport(polypackage::abi::LinkPackage)
      && engine.hasFunctionExport(polypackage::abi::LinkProgram) && engine.hasFunctionExport(polypackage::abi::SelectImplementations);
  if (anyPass && !completePass) return "PolyPass JS: incomplete pass capability";
  if (anyPackage && !completePackage) return "PolyPass JS: incomplete package capability";
  if (!completePass && !completePackage) return "PolyPass JS: bundle exposes neither pass nor package capability";
  if (!completePass) return {};

  String error;
  const auto reported = engine.callInt(abi::AbiVersion, error);
  if (!reported || *reported < 0) return fmt::format("PolyPass JS: missing or non-numeric exports.{}()", abi::AbiVersion);
  if (static_cast<uint32_t>(*reported) != POLYPASS_ABI_VERSION)
    return fmt::format("PolyPass ABI mismatch: plugin={} polyc={}", *reported, POLYPASS_ABI_VERSION);

  const auto count = engine.callInt(abi::PassCount, error);
  if (!count || *count < 0) return fmt::format("PolyPass JS: missing or non-numeric exports.{}", abi::PassCount);
  names.reserve(*count);
  for (int32_t i = 0; i < *count; ++i) {
    auto name = engine.callString(abi::PassName, i, error);
    if (!name) return fmt::format("PolyPass JS: {}({}) returned non-string", abi::PassName, i);
    if (engine.hasFunctionExport(abi::PassDescr))
      if (auto descr = engine.callString(abi::PassDescr, i, error); descr && !descr->empty()) descrs.emplace(*name, *descr);
    names.emplace_back(std::move(*name));
  }
  return {};
}

JsPassRunner::JsPassRunner() : impl(std::make_unique<Impl>()) { impl->engine = makeJsEngine(); }

JsPassRunner::JsPassRunner(std::string path) : JsPassRunner() {
  impl->path = std::move(path);
  impl->tag = "PolyPass[" + impl->path + "]";
}

JsPassRunner::~JsPassRunner() = default;

String JsPassRunner::load() {
  if (impl->loaded) return {};
  if (impl->path.empty()) return "JS plugin path not set";
  const auto source = polyregion::read_string(impl->path);
  if (source.empty()) return fmt::format("PolyPass JS: failed to read {}", impl->path);
  if (auto err = impl->engine->eval(source, impl->path); !err.empty()) return err;
  if (auto err = impl->enumeratePasses(); !err.empty()) return err;
  impl->loaded = true;
  return {};
}

String JsPassRunner::loadModule(std::string_view source) {
  if (auto err = impl->engine->eval(source, "<inline>"); !err.empty()) return err;
  if (auto err = impl->enumeratePasses(); !err.empty()) return err;
  impl->loaded = true;
  return {};
}

std::optional<int32_t> JsPassRunner::intExport(const std::string_view name, String &error) const {
  if (!impl->loaded) {
    error = "JS plugin not loaded";
    return std::nullopt;
  }
  return impl->engine->callInt(name, error);
}

Vector<uint8_t> JsPassRunner::bytesExport(const std::string_view name, const Vector<uint8_t> &input, String &error) {
  if (!impl->loaded) {
    error = "JS plugin not loaded";
    return {};
  }
  return impl->engine->callBytes(name, input, error);
}

std::optional<uint32_t> JsPassRunner::packageAbiVersion() const {
  String error;
  const auto version = intExport(polypackage::abi::AbiVersion, error);
  if (!version || !error.empty()) return std::nullopt;
  return static_cast<uint32_t>(*version);
}

Vector<uint8_t> JsPassRunner::runPackage(const std::string_view operation, const Vector<uint8_t> &request, String &error) {
  if (operation != polypackage::abi::LinkPackage && operation != polypackage::abi::LinkProgram
      && operation != polypackage::abi::SelectImplementations) {
    error = fmt::format("unknown package operation {}", operation);
    return {};
  }
  return bytesExport(operation, request, error);
}

const Vector<String> &JsPassRunner::passNames() const { return impl->names; }

std::optional<String> JsPassRunner::passDescr(std::string_view name) const { return impl->descrs ^ get_maybe(String(name)); }

Vector<uint8_t> JsPassRunner::runPasses(const Vector<String> &steps, const Vector<uint8_t> &programBytes, String &error) {
  if (!impl->loaded) {
    error = "JS plugin not loaded";
    return {};
  }
  return impl->engine->callPasses(steps, programBytes, error);
}

std::string_view JsPassRunner::tag() const { return impl->tag; }

} // namespace polyregion::polypass
