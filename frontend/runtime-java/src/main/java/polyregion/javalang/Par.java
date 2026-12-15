package polyregion.javalang;

import java.util.function.DoubleBinaryOperator;
import java.util.function.IntBinaryOperator;
import java.util.function.IntToDoubleFunction;
import java.util.function.IntToLongFunction;
import java.util.function.IntUnaryOperator;
import java.util.function.LongBinaryOperator;
import polyregion.jvm.runtime.Context;

// never runs: the compiler replaces the whole chain, and reaching a method here means that it did
// not
// double sums follow the JDK compensated summation per block of Ops.BLOCK elements
public final class Par {

  private Par() {
    throw new AssertionError();
  }

  static UnsupportedOperationException unlowered(String operation) {
    return new UnsupportedOperationException(
        "`"
            + operation
            + "` was not lowered: a .par chain must be a single expression ending in a terminal"
            + " operation, compiled with the polyregion annotation processor");
  }

  public static ParInt ints(int[] xs) {
    throw unlowered("Par.ints");
  }

  public static ParLong longs(long[] xs) {
    throw unlowered("Par.longs");
  }

  public static ParDouble doubles(double[] xs) {
    throw unlowered("Par.doubles");
  }

  public static ParInt range(int lo, int hi) {
    throw unlowered("Par.range");
  }

  public static ParInt rangeClosed(int lo, int hi) {
    throw unlowered("Par.rangeClosed");
  }

  public static ParLong range(long lo, long hi) {
    throw unlowered("Par.range");
  }

  public static ParLong rangeClosed(long lo, long hi) {
    throw unlowered("Par.rangeClosed");
  }

  public static void setAll(int[] xs, IntUnaryOperator f) {
    throw unlowered("Par.setAll");
  }

  public static void setAll(Context context, int[] xs, IntUnaryOperator f) {
    throw unlowered("Par.setAll");
  }

  public static void setAll(long[] xs, IntToLongFunction f) {
    throw unlowered("Par.setAll");
  }

  public static void setAll(Context context, long[] xs, IntToLongFunction f) {
    throw unlowered("Par.setAll");
  }

  public static void setAll(double[] xs, IntToDoubleFunction f) {
    throw unlowered("Par.setAll");
  }

  public static void setAll(Context context, double[] xs, IntToDoubleFunction f) {
    throw unlowered("Par.setAll");
  }

  public static void prefix(int[] xs, IntBinaryOperator op) {
    throw unlowered("Par.prefix");
  }

  public static void prefix(Context context, int[] xs, IntBinaryOperator op) {
    throw unlowered("Par.prefix");
  }

  public static void prefix(long[] xs, LongBinaryOperator op) {
    throw unlowered("Par.prefix");
  }

  public static void prefix(Context context, long[] xs, LongBinaryOperator op) {
    throw unlowered("Par.prefix");
  }

  public static void prefix(double[] xs, DoubleBinaryOperator op) {
    throw unlowered("Par.prefix");
  }

  public static void prefix(Context context, double[] xs, DoubleBinaryOperator op) {
    throw unlowered("Par.prefix");
  }

  public static void sort(int[] xs) {
    throw unlowered("Par.sort");
  }

  public static void sort(Context context, int[] xs) {
    throw unlowered("Par.sort");
  }

  public static void sort(long[] xs) {
    throw unlowered("Par.sort");
  }

  public static void sort(Context context, long[] xs) {
    throw unlowered("Par.sort");
  }

  public static void sort(float[] xs) {
    throw unlowered("Par.sort");
  }

  public static void sort(Context context, float[] xs) {
    throw unlowered("Par.sort");
  }

  public static void sort(double[] xs) {
    throw unlowered("Par.sort");
  }

  public static void sort(Context context, double[] xs) {
    throw unlowered("Par.sort");
  }
}
