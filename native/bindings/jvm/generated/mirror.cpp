#include "mirror.h"
using namespace polyregion::generated;
namespace polyregion::generated {
template <typename T> thread_local std::vector<std::unique_ptr<T>> JniClass<T>::cached = {};

template <typename T> T &JniClass<T>::of(JNIEnv *env) {
  jclass found = env->FindClass(T::Name);
  if (!found) {
    env->ExceptionClear();
    throw std::runtime_error(std::string("Cannot find class ") + T::Name);
  }
  for (auto &entry : cached) {
    if (env->IsSameObject(entry->clazz, found)) {
      env->DeleteLocalRef(found);
      return *entry;
    }
  }
  auto &entry = cached.emplace_back(new T(env, found));
  env->DeleteLocalRef(found);
  return *entry;
}

template <typename T> void JniClass<T>::drop(JNIEnv *env) {
  jclass found = env->FindClass(T::Name);
  if (!found) {
    env->ExceptionClear();
    return;
  }
  std::erase_if(cached, [&](auto &entry) {
    if (!env->IsSameObject(entry->clazz, found)) return false;
    env->DeleteGlobalRef(entry->clazz);
    return true;
  });
  env->DeleteLocalRef(found);
}

template struct JniClass<ByteBuffer>;
template struct JniClass<Property>;
template struct JniClass<Dim3>;
template struct JniClass<Policy>;
template struct JniClass<Device>;
template struct JniClass<Platform>;
template struct JniClass<Event>;
template struct JniClass<StructLayout>;
template struct JniClass<Member>;
template struct JniClass<Options>;
template struct JniClass<Compilation>;
template struct JniClass<String>;
template struct JniClass<Runnable>;
template struct JniClass<File>;
} // namespace polyregion::generated
ByteBuffer::ByteBuffer(JNIEnv *env, jclass found)
    : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))),
      allocateDirect_ILjava_nio_ByteBuffer_Method(env->GetStaticMethodID(clazz, "allocateDirect", "(I)Ljava/nio/ByteBuffer;")),
      allocate_ILjava_nio_ByteBuffer_Method(env->GetStaticMethodID(clazz, "allocate", "(I)Ljava/nio/ByteBuffer;")) {};

jobject ByteBuffer::allocateDirect(JNIEnv *env, jint arg0) const {
  return env->CallStaticObjectMethod(clazz, allocateDirect_ILjava_nio_ByteBuffer_Method, arg0);
}
jobject ByteBuffer::allocate(JNIEnv *env, jint arg0) const {
  return env->CallStaticObjectMethod(clazz, allocate_ILjava_nio_ByteBuffer_Method, arg0);
}

Property::Property(JNIEnv *env, jclass found)
    : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))),
      ctor0Method(env->GetMethodID(clazz, "<init>", "(Ljava/lang/String;Ljava/lang/String;)V")) {};

Property::Instance Property::operator()(JNIEnv *env, jstring key, jstring value) const {
  return {*this, env->NewObject(clazz, ctor0Method, key, value)};
}

Dim3::Dim3(JNIEnv *env, jclass found)
    : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))), xField(env->GetFieldID(clazz, "x", "J")),
      yField(env->GetFieldID(clazz, "y", "J")), zField(env->GetFieldID(clazz, "z", "J")),
      ctor0Method(env->GetMethodID(clazz, "<init>", "(JJJ)V")) {};
jlong Dim3::Instance::x(JNIEnv *env) const { return env->GetLongField(instance, meta.xField); }
jlong Dim3::Instance::y(JNIEnv *env) const { return env->GetLongField(instance, meta.yField); }
jlong Dim3::Instance::z(JNIEnv *env) const { return env->GetLongField(instance, meta.zField); }
Dim3::Instance Dim3::operator()(JNIEnv *env, jlong x, jlong y, jlong z) const {
  return {*this, env->NewObject(clazz, ctor0Method, x, y, z)};
}

Policy::Policy(JNIEnv *env, jclass found)
    : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))),
      globalField(env->GetFieldID(clazz, "global", "Lpolyregion/jvm/runtime/Dim3;")),
      localField(env->GetFieldID(clazz, "local", "Lpolyregion/jvm/runtime/Dim3;")),
      localMemoryBytesField(env->GetFieldID(clazz, "localMemoryBytes", "I")),
      ctor0Method(env->GetMethodID(clazz, "<init>", "(Lpolyregion/jvm/runtime/Dim3;)V")),
      ctor1Method(env->GetMethodID(clazz, "<init>", "(Lpolyregion/jvm/runtime/Dim3;Lpolyregion/jvm/runtime/Dim3;)V")),
      ctor2Method(env->GetMethodID(clazz, "<init>", "(Lpolyregion/jvm/runtime/Dim3;Lpolyregion/jvm/runtime/Dim3;I)V")) {};
Dim3::Instance Policy::Instance::global(JNIEnv *env, const Dim3 &clazz_) const {
  return {clazz_, env->GetObjectField(instance, meta.globalField)};
}
Dim3::Instance Policy::Instance::local(JNIEnv *env, const Dim3 &clazz_) const {
  return {clazz_, env->GetObjectField(instance, meta.localField)};
}
jint Policy::Instance::localMemoryBytes(JNIEnv *env) const { return env->GetIntField(instance, meta.localMemoryBytesField); }
Policy::Instance Policy::operator()(JNIEnv *env, jobject global) const { return {*this, env->NewObject(clazz, ctor0Method, global)}; }
Policy::Instance Policy::operator()(JNIEnv *env, jobject global, jobject local) const {
  return {*this, env->NewObject(clazz, ctor1Method, global, local)};
}
Policy::Instance Policy::operator()(JNIEnv *env, jobject global, jobject local, jint localMemoryBytes) const {
  return {*this, env->NewObject(clazz, ctor2Method, global, local, localMemoryBytes)};
}

Device::Device(JNIEnv *env, jclass found)
    : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))),
      ctor0Method(env->GetMethodID(clazz, "<init>", "(JJLjava/lang/String;Z)V")) {};

Device::Instance Device::operator()(JNIEnv *env, jlong nativePeer, jlong id, jstring name, jboolean sharedAddressSpace) const {
  return {*this, env->NewObject(clazz, ctor0Method, nativePeer, id, name, sharedAddressSpace)};
}

Platform::Platform(JNIEnv *env, jclass found)
    : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))),
      ctor0Method(env->GetMethodID(clazz, "<init>", "(JLjava/lang/String;)V")) {};

Platform::Instance Platform::operator()(JNIEnv *env, jlong nativePeer, jstring name) const {
  return {*this, env->NewObject(clazz, ctor0Method, nativePeer, name)};
}

Event::Event(JNIEnv *env, jclass found)
    : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))),
      ctor0Method(env->GetMethodID(clazz, "<init>", "(JJLjava/lang/String;Ljava/lang/String;[Lpolyregion/jvm/compiler/Event;)V")) {};

Event::Instance Event::operator()(JNIEnv *env, jlong epochMillis, jlong elapsedNanos, jstring name, jstring data,
                                  jobjectArray items) const {
  return {*this, env->NewObject(clazz, ctor0Method, epochMillis, elapsedNanos, name, data, items)};
}

StructLayout::StructLayout(JNIEnv *env, jclass found)
    : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))),
      ctor0Method(env->GetMethodID(clazz, "<init>", "(Ljava/lang/String;JJ[Lpolyregion/jvm/compiler/StructLayout$Member;)V")) {};

StructLayout::Instance StructLayout::operator()(JNIEnv *env, jstring name, jlong sizeInBytes, jlong alignment, jobjectArray members) const {
  return {*this, env->NewObject(clazz, ctor0Method, name, sizeInBytes, alignment, members)};
}

Member::Member(JNIEnv *env, jclass found)
    : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))),
      ctor0Method(env->GetMethodID(clazz, "<init>", "(Ljava/lang/String;JJ)V")) {};

Member::Instance Member::operator()(JNIEnv *env, jstring name, jlong offsetInBytes, jlong sizeInBytes) const {
  return {*this, env->NewObject(clazz, ctor0Method, name, offsetInBytes, sizeInBytes)};
}

Options::Options(JNIEnv *env, jclass found)
    : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))), archField(env->GetFieldID(clazz, "arch", "Ljava/lang/String;")),
      targetField(env->GetFieldID(clazz, "target", "B")), ctor0Method(env->GetMethodID(clazz, "<init>", "(BLjava/lang/String;)V")) {};
jstring Options::Instance::arch(JNIEnv *env) const { return reinterpret_cast<jstring>(env->GetObjectField(instance, meta.archField)); }
jbyte Options::Instance::target(JNIEnv *env) const { return env->GetByteField(instance, meta.targetField); }
Options::Instance Options::operator()(JNIEnv *env, jbyte target, jstring arch) const {
  return {*this, env->NewObject(clazz, ctor0Method, target, arch)};
}

Compilation::Compilation(JNIEnv *env, jclass found)
    : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))),
      ctor0Method(env->GetMethodID(clazz, "<init>",
                                   "([B[Ljava/lang/String;[Ljava/lang/String;[Lpolyregion/jvm/compiler/Event;[Lpolyregion/jvm/compiler/"
                                   "StructLayout;Ljava/lang/String;[Ljava/lang/String;)V")) {};

Compilation::Instance Compilation::operator()(JNIEnv *env, jbyteArray program, jobjectArray features, jobjectArray entryArgs,
                                              jobjectArray events, jobjectArray layouts, jstring messages, jobjectArray scratch) const {
  return {*this, env->NewObject(clazz, ctor0Method, program, features, entryArgs, events, layouts, messages, scratch)};
}

String::String(JNIEnv *env, jclass found) : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))) {};

Runnable::Runnable(JNIEnv *env, jclass found)
    : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))), run_VMethod(env->GetMethodID(clazz, "run", "()V")) {};
void Runnable::Instance::run(JNIEnv *env) const { env->CallVoidMethod(instance, meta.run_VMethod); }

File::File(JNIEnv *env, jclass found)
    : clazz(reinterpret_cast<jclass>(env->NewGlobalRef(found))), delete_ZMethod(env->GetMethodID(clazz, "delete", "()Z")) {};
jboolean File::Instance::delete_(JNIEnv *env) const { return env->CallBooleanMethod(instance, meta.delete_ZMethod); }
