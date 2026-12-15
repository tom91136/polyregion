#pragma once
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <jni.h>
namespace polyregion::generated {
template <typename T> struct JniClass {
  struct Instance {
    const T &meta;
    jobject instance;
    Instance(const T &meta, jobject instance) : meta(meta), instance(instance) {}
    template <typename U, typename F> std::optional<U> map(F &&f) {
      return instance ? std::make_optional(f(static_cast<typename T::Instance &>(*this))) : std::nullopt;
    }
  };
  static T &of(JNIEnv *env);
  static void drop(JNIEnv *env);
  auto wrap(JNIEnv *env, jobject instance) {
    using Wrapped = typename T::Instance;
    return Wrapped{static_cast<T &>(*this), instance};
  }

private:
  static thread_local std::vector<std::unique_ptr<T>> cached;
};
struct ByteBuffer : JniClass<ByteBuffer> {
  static constexpr auto Name = "java/nio/ByteBuffer";

  jclass clazz;
  jmethodID allocateDirect_ILjava_nio_ByteBuffer_Method;
  jmethodID allocate_ILjava_nio_ByteBuffer_Method;

private:
  friend struct JniClass<ByteBuffer>;
  ByteBuffer(JNIEnv *env, jclass found);

public:
  jobject allocateDirect(JNIEnv *env, jint arg0) const;
  jobject allocate(JNIEnv *env, jint arg0) const;
};
struct Property : JniClass<Property> {
  static constexpr auto Name = "polyregion/jvm/runtime/Property";

  jclass clazz;
  jmethodID ctor0Method;

private:
  friend struct JniClass<Property>;
  Property(JNIEnv *env, jclass found);

public:
  Instance operator()(JNIEnv *env, jstring key, jstring value) const;
};
struct Dim3 : JniClass<Dim3> {
  static constexpr auto Name = "polyregion/jvm/runtime/Dim3";
  struct Instance : JniClass<Dim3>::Instance {
    using JniClass<Dim3>::Instance::Instance;
    jlong x(JNIEnv *env) const;
    jlong y(JNIEnv *env) const;
    jlong z(JNIEnv *env) const;
  };
  jclass clazz;
  jfieldID xField;
  jfieldID yField;
  jfieldID zField;
  jmethodID ctor0Method;

private:
  friend struct JniClass<Dim3>;
  Dim3(JNIEnv *env, jclass found);

public:
  Instance operator()(JNIEnv *env, jlong x, jlong y, jlong z) const;
};
struct Policy : JniClass<Policy> {
  static constexpr auto Name = "polyregion/jvm/runtime/Policy";
  struct Instance : JniClass<Policy>::Instance {
    using JniClass<Policy>::Instance::Instance;
    Dim3::Instance global(JNIEnv *env, const Dim3 &clazz) const;
    Dim3::Instance local(JNIEnv *env, const Dim3 &clazz) const;
    jint localMemoryBytes(JNIEnv *env) const;
  };
  jclass clazz;
  jfieldID globalField;
  jfieldID localField;
  jfieldID localMemoryBytesField;
  jmethodID ctor0Method;
  jmethodID ctor1Method;
  jmethodID ctor2Method;

private:
  friend struct JniClass<Policy>;
  Policy(JNIEnv *env, jclass found);

public:
  Instance operator()(JNIEnv *env, jobject global) const;
  Instance operator()(JNIEnv *env, jobject global, jobject local) const;
  Instance operator()(JNIEnv *env, jobject global, jobject local, jint localMemoryBytes) const;
};
struct Device : JniClass<Device> {
  static constexpr auto Name = "polyregion/jvm/runtime/Device";

  jclass clazz;
  jmethodID ctor0Method;

private:
  friend struct JniClass<Device>;
  Device(JNIEnv *env, jclass found);

public:
  Instance operator()(JNIEnv *env, jlong nativePeer, jlong id, jstring name, jboolean sharedAddressSpace) const;
};
struct Platform : JniClass<Platform> {
  static constexpr auto Name = "polyregion/jvm/runtime/Platform";

  jclass clazz;
  jmethodID ctor0Method;

private:
  friend struct JniClass<Platform>;
  Platform(JNIEnv *env, jclass found);

public:
  Instance operator()(JNIEnv *env, jlong nativePeer, jstring name) const;
};
struct Event : JniClass<Event> {
  static constexpr auto Name = "polyregion/jvm/compiler/Event";

  jclass clazz;
  jmethodID ctor0Method;

private:
  friend struct JniClass<Event>;
  Event(JNIEnv *env, jclass found);

public:
  Instance operator()(JNIEnv *env, jlong epochMillis, jlong elapsedNanos, jstring name, jstring data, jobjectArray items) const;
};
struct StructLayout : JniClass<StructLayout> {
  static constexpr auto Name = "polyregion/jvm/compiler/StructLayout";

  jclass clazz;
  jmethodID ctor0Method;

private:
  friend struct JniClass<StructLayout>;
  StructLayout(JNIEnv *env, jclass found);

public:
  Instance operator()(JNIEnv *env, jstring name, jlong sizeInBytes, jlong alignment, jobjectArray members) const;
};
struct Member : JniClass<Member> {
  static constexpr auto Name = "polyregion/jvm/compiler/StructLayout$Member";

  jclass clazz;
  jmethodID ctor0Method;

private:
  friend struct JniClass<Member>;
  Member(JNIEnv *env, jclass found);

public:
  Instance operator()(JNIEnv *env, jstring name, jlong offsetInBytes, jlong sizeInBytes) const;
};
struct Options : JniClass<Options> {
  static constexpr auto Name = "polyregion/jvm/compiler/Options";
  struct Instance : JniClass<Options>::Instance {
    using JniClass<Options>::Instance::Instance;
    jstring arch(JNIEnv *env) const;
    jbyte target(JNIEnv *env) const;
  };
  jclass clazz;
  jfieldID archField;
  jfieldID targetField;
  jmethodID ctor0Method;

private:
  friend struct JniClass<Options>;
  Options(JNIEnv *env, jclass found);

public:
  Instance operator()(JNIEnv *env, jbyte target, jstring arch) const;
};
struct Compilation : JniClass<Compilation> {
  static constexpr auto Name = "polyregion/jvm/compiler/Compilation";

  jclass clazz;
  jmethodID ctor0Method;

private:
  friend struct JniClass<Compilation>;
  Compilation(JNIEnv *env, jclass found);

public:
  Instance operator()(JNIEnv *env, jbyteArray program, jobjectArray features, jobjectArray entryArgs, jobjectArray events,
                      jobjectArray layouts, jstring messages, jobjectArray scratch) const;
};
struct String : JniClass<String> {
  static constexpr auto Name = "java/lang/String";

  jclass clazz;

private:
  friend struct JniClass<String>;
  String(JNIEnv *env, jclass found);

public:
};
struct Runnable : JniClass<Runnable> {
  static constexpr auto Name = "java/lang/Runnable";
  struct Instance : JniClass<Runnable>::Instance {
    using JniClass<Runnable>::Instance::Instance;
    void run(JNIEnv *env) const;
  };
  jclass clazz;
  jmethodID run_VMethod;

private:
  friend struct JniClass<Runnable>;
  Runnable(JNIEnv *env, jclass found);

public:
};
struct File : JniClass<File> {
  static constexpr auto Name = "java/io/File";
  struct Instance : JniClass<File>::Instance {
    using JniClass<File>::Instance::Instance;
    jboolean delete_(JNIEnv *env) const;
  };
  jclass clazz;
  jmethodID delete_ZMethod;

private:
  friend struct JniClass<File>;
  File(JNIEnv *env, jclass found);

public:
};
} // namespace polyregion::generated