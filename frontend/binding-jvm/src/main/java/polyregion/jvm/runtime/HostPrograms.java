package polyregion.jvm.runtime;

import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.BooleanSupplier;

public final class HostPrograms {

  private static final Set<String> LOADED = ConcurrentHashMap.newKeySet();

  private static final ReentrantLock LOAD_LOCK = new ReentrantLock();

  private HostPrograms() {
    throw new AssertionError();
  }

  public static void ensureLoaded(String program, BooleanSupplier isLoaded, Runnable load) {
    if (LOADED.contains(program)) return;
    LOAD_LOCK.lock();
    try {
      if (!LOADED.contains(program)) {
        if (!isLoaded.getAsBoolean()) load.run();
        LOADED.add(program);
      }
    } finally {
      LOAD_LOCK.unlock();
    }
  }
}
