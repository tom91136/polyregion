package polyregion.javalang;

import java.io.Serializable;
import java.lang.reflect.Array;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.OptionalDouble;
import java.util.OptionalInt;
import java.util.OptionalLong;
import java.util.function.BinaryOperator;
import java.util.function.DoubleBinaryOperator;
import java.util.function.IntBinaryOperator;
import java.util.function.LongBinaryOperator;
import java.util.function.Supplier;
import polyregion.jvm.Prim;
import polyregion.jvm.runtime.Context;

// values: context or null, source values, terminal values, then the captures of every lambda in
// chain order
public final class Streams {

  private Streams() {
    throw new AssertionError();
  }

  public enum Op {
    SUM,
    PRODUCT,
    MIN,
    MAX,
    LEAST,
    GREATEST,
    COUNT,
    AVERAGE,
    ANY,
    ALL,
    NONE,
    FOLD,
    REDUCE,
    FOR_EACH,
    TO_ARRAY,
    SORTED,
    SORTED_BY,
    SORT,
    SET_ALL,
    PREFIX
  }

  public static final String MAIN = "main";
  public static final String KEEP = "keep";
  public static final String MAP = "map";
  public static final String ORDER = "order";
  public static final String FILL = "fill";
  public static final String SCAN = "scan";
  public static final String TAIL = "tail";
  public static final String EACH = "each";
  public static final String SUMS = "sums";
  public static final String EXTREMA = "extrema";

  public static final char FILTER_STAGE = '?';
  public static final char NO_NEUTRAL = 'I';

  public static final char ARRAY = 'A';
  public static final char RANGE = 'R';
  public static final char CLOSED = 'C';

  static long indexChunk = 1L << 30;
  static long arrayChunk = 1L << 24;
  private static final long MAX_ARRAY_SIZE = Integer.MAX_VALUE - 8;
  private static final Object[] NONE = {};
  private static final Object ZERO = 0;

  public static String shape(
      Op op, char source, char in, char out, String stages, boolean contextFirst) {
    return op.name()
        + ":"
        + source
        + ":"
        + in
        + ":"
        + out
        + ":"
        + stages
        + ":"
        + (contextFirst ? 1 : 0);
  }

  // Spectra arrays hold 4 and 8 byte elements, so a narrower element is held as an int
  public static char held(char kind) {
    return "IJFD".indexOf(kind) >= 0 ? kind : 'I';
  }

  private static Object hold(Object value) {
    if (value instanceof Boolean) return (Boolean) value ? 1 : 0;
    if (value instanceof Character) return (int) (Character) value;
    return value instanceof Byte || value instanceof Short ? ((Number) value).intValue() : value;
  }

  // each run of maps or of filters is one launch, so no function runs twice for an element
  public static List<String> runs(String stages, boolean range) {
    List<String> runs = new ArrayList<>();
    if (range && (stages.isEmpty() || stages.charAt(0) == FILTER_STAGE)) runs.add("");
    int from = 0;
    for (int to = 1; to <= stages.length(); to++) {
      boolean last = to == stages.length();
      if (last || (stages.charAt(to) == FILTER_STAGE) != (stages.charAt(from) == FILTER_STAGE)) {
        runs.add(stages.substring(from, to));
        from = to;
      }
    }
    return runs;
  }

  public static String siteName(String key, String role) {
    return CompiledLaunch.PACKAGE + ".Stream$" + key + "$" + role;
  }

  public static final class Stored implements Serializable {
    private static final long serialVersionUID = 1L;

    public final Object[] callables;

    public Stored(Object[] callables) {
      this.callables = callables;
    }
  }

  public static Stored stored(Object[] callables) {
    return new Stored(callables);
  }

  public static int runInt(Class<?> home, String key, String shape, Object[] values) {
    return (Integer) run(home, key, shape, values);
  }

  public static long runLong(Class<?> home, String key, String shape, Object[] values) {
    return (Long) run(home, key, shape, values);
  }

  public static double runDouble(Class<?> home, String key, String shape, Object[] values) {
    return (Double) run(home, key, shape, values);
  }

  public static boolean runBoolean(Class<?> home, String key, String shape, Object[] values) {
    return (Boolean) run(home, key, shape, values);
  }

  public static void runVoid(Class<?> home, String key, String shape, Object[] values) {
    run(home, key, shape, values);
  }

  public static int[] runIntArray(Class<?> home, String key, String shape, Object[] values) {
    return (int[]) run(home, key, shape, values);
  }

  public static long[] runLongArray(Class<?> home, String key, String shape, Object[] values) {
    return (long[]) run(home, key, shape, values);
  }

  public static double[] runDoubleArray(Class<?> home, String key, String shape, Object[] values) {
    return (double[]) run(home, key, shape, values);
  }

  public static OptionalInt runOptionalInt(
      Class<?> home, String key, String shape, Object[] values) {
    Object value = run(home, key, shape, values);
    return value == null ? OptionalInt.empty() : OptionalInt.of((Integer) value);
  }

  public static OptionalLong runOptionalLong(
      Class<?> home, String key, String shape, Object[] values) {
    Object value = run(home, key, shape, values);
    return value == null ? OptionalLong.empty() : OptionalLong.of((Long) value);
  }

  public static OptionalDouble runOptionalDouble(
      Class<?> home, String key, String shape, Object[] values) {
    Object value = run(home, key, shape, values);
    return value == null ? OptionalDouble.empty() : OptionalDouble.of((Double) value);
  }

  // null when a reduction has no elements
  public static Object run(
      String site,
      String shape,
      Supplier<Map<String, RuntimeLowering.Compiled>> compiled,
      Object[] values) {
    return new Chain(
            shape,
            values,
            (role, context, args, captured) ->
                Launch.step(site, compiled, role, context, args, captured))
        .run();
  }

  private static Object run(Class<?> home, String key, String shape, Object[] values) {
    int last = values.length - 1;
    if (last < 0 || !(values[last] instanceof Stored))
      return new Chain(
              shape,
              values,
              (role, context, args, captured) ->
                  Launch.step(home, siteName(key, role), context, args, captured))
          .run();
    Object[] callables = ((Stored) values[last]).callables;
    return new Chain(
            shape,
            Arrays.copyOf(values, last),
            (role, context, args, captured) ->
                Launch.chain(home, shape, role, context, args, captured, callables))
        .run();
  }

  private interface Steps {
    Object run(String role, Context context, Object[] args, Object[] captured);
  }

  private static final class Materialised {
    final Object array;
    final int length;

    Materialised(Object array, int length) {
      this.array = array;
      this.length = length;
    }

    Object trimmed() {
      return Array.getLength(array) == length ? array : copyOf(array, 0, length);
    }
  }

  private static Object newArray(char type, int length) {
    return Array.newInstance(Prim.of(type).type, length);
  }

  private static Object copyOf(Object array, int from, int to) {
    Object copy = Array.newInstance(array.getClass().getComponentType(), to - from);
    System.arraycopy(array, from, copy, 0, to - from);
    return copy;
  }

  private static Object coerce(Object value, char type) {
    if (!(value instanceof Number)) return value;
    Number number = (Number) value;
    switch (type) {
      case 'Z':
        return number.intValue() != 0;
      case 'C':
        return (char) number.intValue();
      case 'B':
        return number.byteValue();
      case 'S':
        return number.shortValue();
      case 'I':
        return number.intValue();
      case 'J':
        return number.longValue();
      case 'F':
        return number.floatValue();
      default:
        return number.doubleValue();
    }
  }

  private static IntBinaryOperator ints(Op op) {
    switch (op) {
      case PRODUCT:
        return Ops::productI;
      case MIN:
        return Ops::minI;
      case MAX:
        return Ops::maxI;
      default:
        return Ops::sumI;
    }
  }

  private static LongBinaryOperator longs(Op op) {
    switch (op) {
      case PRODUCT:
        return Ops::productJ;
      case MIN:
        return Ops::minJ;
      case MAX:
        return Ops::maxJ;
      default:
        return Ops::sumJ;
    }
  }

  private static BinaryOperator<Float> floats(Op op) {
    switch (op) {
      case PRODUCT:
        return Ops::productF;
      case LEAST:
        return Ops::leastF;
      case GREATEST:
        return Ops::greatestF;
      default:
        return Ops::sumF;
    }
  }

  private static DoubleBinaryOperator doubles(Op op) {
    switch (op) {
      case PRODUCT:
        return Ops::productD;
      case MIN:
        return Ops::minD;
      case MAX:
        return Ops::maxD;
      case LEAST:
        return Ops::leastD;
      case GREATEST:
        return Ops::greatestD;
      default:
        return Ops::sumD;
    }
  }

  private static Object combine(Op op, Object a, Object b) {
    if (a instanceof Integer) return ints(op).applyAsInt((Integer) a, (Integer) b);
    if (a instanceof Long) return longs(op).applyAsLong((Long) a, (Long) b);
    if (a instanceof Float) return floats(op).apply((Float) a, (Float) b);
    return doubles(op).applyAsDouble((Double) a, (Double) b);
  }

  private static Object neutral(Op op, char type) {
    switch (op) {
      case PRODUCT:
        return coerce(1, type);
      case LEAST:
        return coerce(Double.NaN, type);
      case MIN:
        return type == 'I'
            ? (Object) Integer.MAX_VALUE
            : type == 'J' ? (Object) Long.MAX_VALUE : coerce(Double.POSITIVE_INFINITY, type);
      case MAX:
      case GREATEST:
        return type == 'I'
            ? (Object) Integer.MIN_VALUE
            : type == 'J' ? (Object) Long.MIN_VALUE : coerce(Double.NEGATIVE_INFINITY, type);
      default:
        return coerce(0, type);
    }
  }

  private static final class Chain {
    final Steps steps;
    final Op op;
    final char source;
    final char in;
    final char out;
    final List<String> runs;
    final boolean filtered;
    final Context context;
    final Object origin;
    final long lo;
    final Object initial;
    final Object[] captured;
    final long n;

    Chain(String shape, Object[] values, Steps steps) {
      String[] parts = shape.split(":", -1);
      this.steps = steps;
      this.op = Op.valueOf(parts[0]);
      this.source = parts[1].charAt(0);
      this.in = parts[2].charAt(0);
      this.out = parts[3].charAt(0);
      this.filtered = parts[4].indexOf(FILTER_STAGE) >= 0;
      this.runs = runs(parts[4], source != ARRAY);
      boolean contextFirst = parts[5].equals("1");
      int at = 0;
      Context selected = contextFirst ? (Context) values[at++] : null;
      if (source == ARRAY) {
        origin = values[at++];
        n = Array.getLength(origin);
        lo = 0;
      } else {
        lo = ((Number) values[at++]).longValue();
        long hi = ((Number) values[at++]).longValue();
        origin = null;
        boolean empty = source == CLOSED ? hi < lo : hi <= lo;
        n =
            empty
                ? 0
                : source == CLOSED
                    ? Math.addExact(Math.subtractExact(hi, lo), 1)
                    : Math.subtractExact(hi, lo);
      }
      this.context = contextFirst ? selected : (Context) values[at++];
      this.initial = op == Op.FOLD ? hold(coerce(values[at++], out)) : null;
      this.captured = Arrays.copyOfRange(values, at, values.length);
    }

    Object base(long offset) {
      return source == ARRAY ? origin : coerce(lo + offset, in);
    }

    long step(long chunk) {
      return source == ARRAY ? n : chunk;
    }

    int length(long offset, long step) {
      return (int) Math.min(step, n - offset);
    }

    Object launchInto(Object[] outputs, String role, Object base, Object neutral, Object... args) {
      Object[] all = new Object[captured.length + 2 + outputs.length];
      all[0] = base;
      all[1] = neutral;
      System.arraycopy(captured, 0, all, 2, captured.length);
      System.arraycopy(outputs, 0, all, captured.length + 2, outputs.length);
      return steps.run(role, context, args, all);
    }

    Object launch(String role, Object base, Object neutral, Object... args) {
      return launchInto(NONE, role, base, neutral, args);
    }

    Object run() {
      switch (op) {
        case TO_ARRAY:
          return toArray();
        case SORTED:
        case SORTED_BY:
          Object sorted = toArray();
          sort(sorted, Array.getLength(sorted));
          return sorted;
        case SORT:
          sort(origin, (int) n);
          return null;
        case FOR_EACH:
          long step = step(indexChunk);
          for (long offset = 0; offset < n; offset += step)
            launch(EACH, base(offset), ZERO, (long) length(offset, step), null);
          return null;
        case SET_ALL:
          if (n > 0) launch(FILL, origin, ZERO, origin, (int) n, null);
          return null;
        case PREFIX:
          if (n > 1) {
            Object scanned = newArray(out, (int) n);
            launch(SCAN, origin, ZERO, origin, scanned, (int) n, null);
            System.arraycopy(scanned, 0, origin, 0, (int) n);
          }
          return null;
        case COUNT:
          return !filtered ? n : n == 0 ? (Object) 0L : total(Op.SUM, 0L);
        case ANY:
          return n != 0 && (Long) total(Op.SUM, 0L) > 0;
        case ALL:
        case NONE:
          return n == 0 || (Long) total(Op.SUM, 0L) == 0;
        case FOLD:
          return coerce(n == 0 ? initial : merged(partials(initial), initial), out);
        case REDUCE:
          return coerce(reduced(), out);
        case AVERAGE:
          return average();
        case SUM:
          if (out != 'D') return n == 0 ? neutral(op, out) : total(op, neutral(op, out));
          Ops.Sum sum = compensated(new long[1]);
          return sum == null ? neutral(op, out) : (Object) Ops.sumValue(sum);
        case PRODUCT:
          return n == 0 ? neutral(op, out) : total(op, neutral(op, out));
        default:
          return n == 0 ? null : filtered ? extremum() : total(op, neutral(op, out));
      }
    }

    void sort(Object array, int length) {
      if (length > 1) launch(ORDER, base(0), ZERO, array, length, null);
    }

    Materialised materialise(Object base, int length) {
      Object current = base;
      char kind = in;
      int size = length;
      for (int i = 0; i < runs.size(); i++) {
        String run = runs.get(i);
        boolean filter = run.indexOf(FILTER_STAGE) >= 0;
        if (!filter && !run.isEmpty()) kind = run.charAt(run.length() - 1);
        Object result = newArray(held(kind), size);
        if (filter) size = (Integer) launch(KEEP + i, base, ZERO, current, size, result, null);
        else if (i == 0 && source != ARRAY) launch(MAP + i, base, ZERO, result, size, null);
        else launch(MAP + i, base, ZERO, current, result, size, null);
        if (size == 0) return new Materialised(newArray(held(out), 0), 0);
        current = result;
      }
      return new Materialised(current, size);
    }

    Object toArray() {
      if (n == 0) return newArray(out, 0);
      if (source == ARRAY) {
        Object array = materialise(origin, (int) n).trimmed();
        return array == origin ? copyOf(array, 0, (int) n) : array;
      }
      if (!filtered) {
        if (n >= MAX_ARRAY_SIZE) throw tooLarge();
        return materialise(base(0), (int) n).array;
      }
      List<Object> parts = new ArrayList<>();
      long total = 0;
      for (long offset = 0; offset < n; offset += arrayChunk) {
        Materialised m = materialise(base(offset), length(offset, arrayChunk));
        total += m.length;
        if (total >= MAX_ARRAY_SIZE) throw tooLarge();
        parts.add(m.trimmed());
      }
      if (parts.size() == 1) return parts.get(0);
      Object all = newArray(out, (int) total);
      int at = 0;
      for (Object part : parts) {
        System.arraycopy(part, 0, all, at, Array.getLength(part));
        at += Array.getLength(part);
      }
      return all;
    }

    static IllegalArgumentException tooLarge() {
      return new IllegalArgumentException("Stream size exceeds max array size");
    }

    Object tail(Object array, int length) {
      Object first = Array.get(array, 0);
      return length == 1
          ? first
          : launch(TAIL, base(0), ZERO, copyOf(array, 1, length), length - 1, first, null);
    }

    Object merged(List<Object> parts, Object neutral) {
      if (parts.size() == 1) return parts.get(0);
      Object packed = newArray(held(out), parts.size());
      for (int i = 0; i < parts.size(); i++) Array.set(packed, i, parts.get(i));
      return neutral == null
          ? tail(packed, parts.size())
          : launch(TAIL, base(0), ZERO, packed, parts.size(), neutral, null);
    }

    Object reduced() {
      if (n == 0) return null;
      List<Object> parts = new ArrayList<>();
      long step = step(filtered ? arrayChunk : indexChunk);
      for (long offset = 0; offset < n; offset += step) {
        int length = length(offset, step);
        if (filtered) {
          Materialised m = materialise(base(offset), length);
          if (m.length > 0) parts.add(tail(m.array, m.length));
        } else {
          Object first = Array.get(materialise(base(offset), 1).array, 0);
          parts.add(
              length == 1
                  ? first
                  : launch(MAIN, base(offset + 1), first, (long) length - 1, first, null, null));
        }
      }
      return parts.isEmpty() ? null : merged(parts, null);
    }

    List<Object> partials(Object neutral) {
      List<Object> parts = new ArrayList<>();
      long step = step(indexChunk);
      for (long offset = 0; offset < n; offset += step) {
        int length = length(offset, step);
        parts.add(
            source == ARRAY
                ? launch(MAIN, origin, neutral, origin, length, neutral, null, null)
                : launch(MAIN, base(offset), neutral, (long) length, neutral, null, null));
      }
      return parts;
    }

    static Object total(Op op, List<Object> parts) {
      Object total = parts.get(0);
      for (Object part : parts.subList(1, parts.size())) total = combine(op, total, part);
      return total;
    }

    Object total(Op op, Object neutral) {
      return total(op, partials(neutral));
    }

    Ops.Sum compensated(long[] count) {
      Ops.Sum total = null;
      long step = step(indexChunk);
      for (long offset = 0; offset < n; offset += step) {
        long length = length(offset, step);
        int blocks = Ops.blocks(length);
        double[] sums = new double[4 * blocks];
        launchInto(new Object[] {sums}, SUMS, base(offset), length, (long) blocks, null);
        for (int b = 0; b < blocks; b++) {
          long kept = (long) sums[4 * b + 3];
          if (kept == 0) continue;
          count[0] += kept;
          Ops.Sum block = new Ops.Sum(sums[4 * b], sums[4 * b + 1], sums[4 * b + 2]);
          total = total == null ? block : Ops.sumMerge(total, block);
        }
      }
      return total;
    }

    Object extremum() {
      Object best = null;
      long step = step(indexChunk);
      for (long offset = 0; offset < n; offset += step) {
        long length = length(offset, step);
        int blocks = Ops.blocks(length);
        Object values = newArray(out, 2 * blocks);
        long[] counts = new long[2 * blocks];
        launchInto(
            new Object[] {values, counts}, EXTREMA, base(offset), length, (long) blocks, null);
        for (int b = 0; b < blocks; b++) {
          if (counts[2 * b + 1] == 0) continue;
          Object value = Array.get(values, 2 * b);
          best = best == null ? value : combine(op, best, value);
        }
      }
      return best;
    }

    Object average() {
      if (n == 0) return null;
      long[] count = {0};
      if (out == 'D') {
        Ops.Sum sum = compensated(count);
        return sum == null ? null : (Object) (Ops.sumValue(sum) / count[0]);
      }
      if (!filtered) return ((Long) total(Op.SUM, 0L)).doubleValue() / n;
      List<Object> parts = new ArrayList<>();
      long step = step(arrayChunk);
      for (long offset = 0; offset < n; offset += step) {
        Materialised m = materialise(base(offset), length(offset, step));
        if (m.length == 0) continue;
        count[0] += m.length;
        parts.add(launch(MAIN, base(offset), 0L, m.array, m.length, 0L, null, null));
      }
      return parts.isEmpty()
          ? null
          : (Object) (((Long) total(Op.SUM, parts)).doubleValue() / count[0]);
    }
  }
}
