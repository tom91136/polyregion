#pragma once

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Signals.h"

#include "jni_utils.h"

// LLVM registers once per process, and its handlers would take the faults the JVM raises to stop its threads
inline void claimLLVMSignals() {
#ifndef _WIN32
  const SignalGuard guard;
  llvm::sys::RemoveFileOnSignal("");
  llvm::sys::DontRemoveFileOnSignal("");
#endif
}
