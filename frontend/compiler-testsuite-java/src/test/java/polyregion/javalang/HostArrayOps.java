package polyregion.javalang;

import java.io.Serializable;
import polyregion.jvm.runtime.HostArray;

/** Launch stubs that take polyrt-backed host arrays. The bodies never run after lowering. */
public final class HostArrayOps {

  private HostArrayOps() {}

  @FunctionalInterface
  public interface Predicate extends Serializable {
    boolean test(int value);
  }

  @Interface("spectra:spectra.copy")
  public static void copy(HostArray<Integer> in, int n, int[] out) {
    Launch.call("spectra:spectra.copy", null, new Object[] {in, n, out});
  }

  @Interface("spectra:spectra.copy")
  public static void copy(int[] in, int n, HostArray<Integer> out) {
    Launch.call("spectra:spectra.copy", null, new Object[] {in, n, out});
  }

  @Interface("spectra:spectra.copy")
  public static void copy(HostArray<Integer> in, int n, HostArray<Integer> out) {
    Launch.call("spectra:spectra.copy", null, new Object[] {in, n, out});
  }

  @Interface("spectra:spectra.count_if")
  public static int countIf(int[] in, int n, Predicate predicate) {
    return (Integer) Launch.call("spectra:spectra.count_if", null, new Object[] {in, n, predicate});
  }
}
