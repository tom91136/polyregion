#include <cstdio>
#include <memory>
#include <unordered_map>

#if defined(__linux__)
  #include <pthread.h>

  #include <sys/resource.h>
#endif

#include "aspartame/all.hpp"
#include "fmt/format.h"
#include "quickjs.h"

#include "polyregion/polypackage_symbols.h"
#include "polyregion/polypass.h"

#include "generated/polypass_symbols.h"
#include "js_cache.h"
#include "js_engine.h"

namespace polyregion::polypass {

using namespace aspartame;

namespace {

String formatException(JSContext *ctx) {
  JSValue ex = JS_GetException(ctx);
  const char *msg = JS_ToCString(ctx, ex);
  String out = msg ? msg : "<no exception message>";
  JSValue stack = JS_GetPropertyStr(ctx, ex, "stack");
  if (!JS_IsUndefined(stack)) {
    if (const char *s = JS_ToCString(ctx, stack); s) {
      out += "\n";
      out += s;
      JS_FreeCString(ctx, s);
    }
  }
  JS_FreeValue(ctx, stack);
  if (msg) JS_FreeCString(ctx, msg);
  JS_FreeValue(ctx, ex);
  return out;
}

JSValue consoleWrite(JSContext *ctx, JSValueConst /*this_val*/, int argc, JSValueConst *argv) {
  for (int i = 0; i < argc; ++i) {
    if (i != 0) std::fputc(' ', stderr);
    if (const char *s = JS_ToCString(ctx, argv[i])) {
      std::fputs(s, stderr);
      JS_FreeCString(ctx, s);
    }
  }
  std::fputc('\n', stderr);
  return JS_UNDEFINED;
}

void noopFreeArrayBuffer(JSRuntime * /*rt*/, void * /*opaque*/, void * /*ptr*/) {}

String qjsCacheTag() { return fmt::format("qjs-{}.{}.{}-{}", QJS_VERSION_MAJOR, QJS_VERSION_MINOR, QJS_VERSION_PATCH, hostArchTag()); }

JSValue getExportFn(JSContext *ctx, const char *name) {
  JSValue global = JS_GetGlobalObject(ctx);
  JSValue exports = JS_GetPropertyStr(ctx, global, "exports");
  JSValue fn = JS_GetPropertyStr(ctx, exports, name);
  JS_FreeValue(ctx, exports);
  JS_FreeValue(ctx, global);
  return fn;
}

void updateStackTop(JSRuntime *rt) {
  JS_UpdateStackTop(rt);
#if defined(__linux__)
  rlimit limit{};
  if (getrlimit(RLIMIT_STACK, &limit) != 0 || limit.rlim_cur == RLIM_INFINITY) return;
  pthread_attr_t attr;
  if (pthread_getattr_np(pthread_self(), &attr) != 0) return;
  void *low = nullptr;
  size_t size = 0;
  const int status = pthread_attr_getstack(&attr, &low, &size);
  pthread_attr_destroy(&attr);
  if (status != 0) return;
  const auto sp = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
  JS_SetMaxStackSize(rt, (sp - reinterpret_cast<uintptr_t>(low)) / 2);
#endif
}

struct QjsEngine final : JsEngine {
  JSRuntime *rt = nullptr;
  JSContext *ctx = nullptr;

  QjsEngine() {
    rt = JS_NewRuntime();
    ctx = JS_NewContext(rt);
    JSValue global = JS_GetGlobalObject(ctx);
    JSValue console = JS_NewObject(ctx);
    for (const char *m : {"log", "error", "warn", "info", "debug"})
      JS_SetPropertyStr(ctx, console, m, JS_NewCFunction(ctx, consoleWrite, m, 1));
    JS_SetPropertyStr(ctx, global, "console", console);
    JS_FreeValue(ctx, global);
  }

  ~QjsEngine() override {
    if (ctx) JS_FreeContext(ctx);
    if (rt) JS_FreeRuntime(rt);
  }

  // a borrowed Uint8Array over `input`; QuickJS never frees it through the callback
  JSValue uint8Array(const Vector<uint8_t> &input) const {
    static uint8_t empty = 0;
    auto *data = input.empty() ? &empty : const_cast<uint8_t *>(input.data());
    return JS_NewUint8Array(ctx, data, input.size(), noopFreeArrayBuffer, nullptr, false);
  }

  Vector<uint8_t> readUint8Array(JSValue result, String &error, const std::string_view what) const {
    Vector<uint8_t> out;
    if (JS_GetTypedArrayType(result) != JS_TYPED_ARRAY_UINT8) {
      error = fmt::format("{}: return value must be Uint8Array", what);
      return out;
    }
    size_t size = 0;
    uint8_t *data = JS_GetUint8Array(ctx, &size, result);
    if (!data && size != 0) error = fmt::format("{}: failed to read Uint8Array result", what);
    if (data && size > 0) out.assign(data, data + size);
    return out;
  }

  String eval(const std::string_view source, const std::string_view moduleId) override {
    updateStackTop(rt);
    JSValue global = JS_GetGlobalObject(ctx);
    JS_SetPropertyStr(ctx, global, "exports", JS_NewObject(ctx));
    JS_FreeValue(ctx, global);

    const auto tag = qjsCacheTag();

    // Cached HBC may fail (corruption or intra-tag skew); fall through to recompile.
    if (auto cached = readJsCache(tag, source)) {
      JSValue obj = JS_ReadObject(ctx, cached->data(), cached->size(), JS_READ_OBJ_BYTECODE);
      if (!JS_IsException(obj)) {
        JSValue r = JS_EvalFunction(ctx, obj);
        if (!JS_IsException(r)) {
          JS_FreeValue(ctx, r);
          return {};
        }
        JS_FreeValue(ctx, r);
      } else {
        JS_FreeValue(ctx, obj);
      }
      JS_FreeValue(ctx, JS_GetException(ctx));
    }

    const String moduleIdStr(moduleId);
    JSValue obj = JS_Eval(ctx, source.data(), source.size(), moduleIdStr.c_str(), JS_EVAL_TYPE_GLOBAL | JS_EVAL_FLAG_COMPILE_ONLY);
    if (JS_IsException(obj)) {
      JS_FreeValue(ctx, obj);
      return formatException(ctx);
    }
    size_t bcSize = 0;
    if (uint8_t *bc = JS_WriteObject(ctx, &bcSize, obj, JS_WRITE_OBJ_BYTECODE | JS_WRITE_OBJ_REFERENCE)) {
      writeJsCache(tag, source, bc, bcSize);
      js_free(ctx, bc);
    }
    JSValue r = JS_EvalFunction(ctx, obj);
    if (JS_IsException(r)) {
      JS_FreeValue(ctx, r);
      return formatException(ctx);
    }
    JS_FreeValue(ctx, r);
    return {};
  }

  bool hasExport(const std::string_view name) const override {
    JSValue value = getExportFn(ctx, String(name).c_str());
    const bool present = !JS_IsUndefined(value);
    JS_FreeValue(ctx, value);
    return present;
  }

  bool hasFunctionExport(const std::string_view name) const override {
    JSValue value = getExportFn(ctx, String(name).c_str());
    const bool present = JS_IsFunction(ctx, value);
    JS_FreeValue(ctx, value);
    return present;
  }

  Opt<int32_t> callInt(const std::string_view name, String &error) const override {
    updateStackTop(rt);
    const String exportName(name);
    JSValue fn = getExportFn(ctx, exportName.c_str());
    if (!JS_IsFunction(ctx, fn)) {
      error = fmt::format("PolyPass JS: exports.{} is not a function", name);
      JS_FreeValue(ctx, fn);
      return std::nullopt;
    }
    JSValue global = JS_GetGlobalObject(ctx);
    JSValue result = JS_Call(ctx, fn, global, 0, nullptr);
    JS_FreeValue(ctx, global);
    JS_FreeValue(ctx, fn);
    if (JS_IsException(result)) {
      error = formatException(ctx);
      JS_FreeValue(ctx, result);
      return std::nullopt;
    }
    int32_t value = 0;
    if (JS_ToInt32(ctx, &value, result)) {
      error = fmt::format("PolyPass JS: exports.{} returned a non-integer", name);
      JS_FreeValue(ctx, result);
      return std::nullopt;
    }
    JS_FreeValue(ctx, result);
    return value;
  }

  Opt<String> callString(const std::string_view name, const int32_t arg, String &error) const override {
    updateStackTop(rt);
    const String exportName(name);
    JSValue fn = getExportFn(ctx, exportName.c_str());
    if (!JS_IsFunction(ctx, fn)) {
      error = fmt::format("PolyPass JS: exports.{} is not a function", name);
      JS_FreeValue(ctx, fn);
      return std::nullopt;
    }
    JSValue global = JS_GetGlobalObject(ctx);
    JSValue jsArg = JS_NewInt32(ctx, arg);
    JSValue result = JS_Call(ctx, fn, global, 1, &jsArg);
    JS_FreeValue(ctx, global);
    JS_FreeValue(ctx, jsArg);
    JS_FreeValue(ctx, fn);
    if (JS_IsException(result)) {
      error = formatException(ctx);
      JS_FreeValue(ctx, result);
      return std::nullopt;
    }
    if (!JS_IsString(result)) {
      JS_FreeValue(ctx, result);
      return std::nullopt;
    }
    const char *cs = JS_ToCString(ctx, result);
    String out = cs ? cs : "";
    if (cs) JS_FreeCString(ctx, cs);
    JS_FreeValue(ctx, result);
    return out;
  }

  Vector<uint8_t> callBytes(const std::string_view name, const Vector<uint8_t> &input, String &error) override {
    updateStackTop(rt);
    Vector<uint8_t> out;
    const String exportName(name);
    JSValue fn = getExportFn(ctx, exportName.c_str());
    if (!JS_IsFunction(ctx, fn)) {
      error = fmt::format("PolyPass JS: exports.{} is not a function", name);
      JS_FreeValue(ctx, fn);
      return out;
    }
    JSValue argument = uint8Array(input);
    if (JS_IsException(argument)) {
      error = formatException(ctx);
      JS_FreeValue(ctx, fn);
      return out;
    }
    JSValue global = JS_GetGlobalObject(ctx);
    JSValue result = JS_Call(ctx, fn, global, 1, &argument);
    JS_FreeValue(ctx, global);
    JS_FreeValue(ctx, argument);
    JS_FreeValue(ctx, fn);
    if (JS_IsException(result)) {
      error = formatException(ctx);
      JS_FreeValue(ctx, result);
      return out;
    }
    out = readUint8Array(result, error, name);
    JS_FreeValue(ctx, result);
    return out;
  }

  Vector<uint8_t> callPasses(const Vector<String> &steps, const Vector<uint8_t> &programBytes, String &error) override {
    updateStackTop(rt);
    Vector<uint8_t> out;
    JSValue runFn = getExportFn(ctx, abi::RunPasses);
    if (!JS_IsFunction(ctx, runFn)) {
      error = fmt::format("PolyPass JS: exports.{} is not a function", abi::RunPasses);
      JS_FreeValue(ctx, runFn);
      return out;
    }
    JSValue stepsArr = JS_NewArray(ctx);
    steps                                              //
        | zip_with_index<uint32_t>()                   //
        | for_each([&](const auto &s, const auto &i) { //
            JS_SetPropertyUint32(ctx, stepsArr, i, JS_NewStringLen(ctx, s.data(), s.size()));
          });
    JSValue bufVal = uint8Array(programBytes);
    if (JS_IsException(bufVal)) {
      error = formatException(ctx);
      JS_FreeValue(ctx, stepsArr);
      JS_FreeValue(ctx, runFn);
      return out;
    }
    JSValue argv[2] = {stepsArr, bufVal};
    JSValue global = JS_GetGlobalObject(ctx);
    JSValue result = JS_Call(ctx, runFn, global, 2, argv);
    JS_FreeValue(ctx, global);
    JS_FreeValue(ctx, stepsArr);
    JS_FreeValue(ctx, bufVal);
    JS_FreeValue(ctx, runFn);
    if (JS_IsException(result)) {
      error = formatException(ctx);
      JS_FreeValue(ctx, result);
      return out;
    }
    out = readUint8Array(result, error, abi::RunPasses);
    JS_FreeValue(ctx, result);
    return out;
  }
};

} // namespace

std::unique_ptr<JsEngine> makeJsEngine() { return std::make_unique<QjsEngine>(); }

} // namespace polyregion::polypass
