package polyregion;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertSame;
import static polyregion.javalang.Offloads.offload;

import java.nio.ByteBuffer;
import java.util.List;
import org.junit.Test;
import polyregion.javalang.OffloadRunnable;
import polyregion.jvm.marshal.Codec;
import polyregion.jvm.marshal.Codecs;
import polyregion.jvm.marshal.Marshal;
import polyregion.jvm.marshal.MarshalException;
import polyregion.jvm.marshal.TypeLayout;

public class StructTest extends BaseSuite {

  static final class Point {
    int x;
    int y;

    Point(int x, int y) {
      this.x = x;
      this.y = y;
    }
  }

  static final class Nested {
    Point a;
    Point b;

    Nested(Point a, Point b) {
      this.a = a;
      this.b = b;
    }
  }

  static final class Bag {
    Point[] ps;

    Bag(Point[] ps) {
      this.ps = ps;
    }
  }

  static final class Row {
    int[] xs;

    Row(int[] xs) {
      this.xs = xs;
    }
  }

  static final class Mixture {
    byte b;
    char c;
    short s;
    int i;
    long l;
    float f;
    double d;
    boolean z;
  }

  @Test
  public void readsFieldOfCapturedObject() {
    Point p = new Point(3, 4);
    assertMatchesJdk(() -> p.x + p.y);
  }

  @Test
  public void writesFieldOfCapturedObject() {
    Point p = new Point(1, 1);
    OffloadRunnable r = () -> p.x = 42;
    polyregion.javalang.Offloads.offload(r);
    assertEquals(42, p.x);
  }

  @Test
  public void readsNestedField() {
    Nested n = new Nested(new Point(1, 2), new Point(3, 4));
    assertMatchesJdk(() -> n.a.x + n.b.y);
  }

  private final int outerBase = 5;

  final class Inner {
    final int k;

    Inner(int k) {
      this.k = k;
    }

    int value() {
      return k + outerBase;
    }
  }

  @Test
  public void constructsInnerClassWithOuterInstance() {
    assertMatchesJdk(
        () -> {
          Inner inner = new Inner(7);
          return inner.value();
        });
  }

  @Test
  public void constructsNestedObjectInKernel() {
    assertMatchesJdk(
        () -> {
          Nested n = new Nested(new Point(1, 2), new Point(3, 4));
          return n.a.x * 1000 + n.b.y;
        });
  }

  @Test
  public void writesNestedField() {
    Point a = new Point(1, 2);
    Nested n = new Nested(a, new Point(3, 4));
    OffloadRunnable r = () -> n.a.x = n.b.y * 10;
    polyregion.javalang.Offloads.offload(r);
    assertEquals(40, n.a.x);
    assertEquals(40, a.x);
  }

  @Test
  public void readsEveryFieldWidth() {
    Mixture m = new Mixture();
    m.b = 1;
    m.c = 2;
    m.s = 3;
    m.i = 4;
    m.l = 5L;
    m.f = 6.0f;
    m.d = 7.0;
    m.z = true;
    assertMatchesJdk(() -> m.b + m.c + m.s + m.i + m.l + m.f + m.d + (m.z ? 1 : 0));
  }

  static final class Computed {
    int a;
    int b;

    Computed(int n) {
      a = n * 2;
      b = a + 1;
    }
  }

  static final class PartlyInitialised {
    int set;
    int left;

    PartlyInitialised(int n) {
      set = n;
    }
  }

  @Test
  public void allocatesObjectInRegion() {
    assertMatchesJdk(
        () -> {
          Point p = new Point(2, 5);
          return p.x * p.y;
        });
  }

  @Test
  public void allocatesTwoObjectsThatDoNotAlias() {
    assertMatchesJdk(
        () -> {
          Point a = new Point(1, 2);
          Point b = new Point(30, 40);
          a.x = 7;
          return a.x * 1000 + a.y * 100 + b.x + b.y;
        });
  }

  @Test
  public void allocatesInALoop() {
    assertMatchesJdk(
        () -> {
          int acc = 0;
          for (int i = 0; i < 4; i++) {
            Point p = new Point(i, i + 1);
            acc += p.x * p.y;
          }
          return acc;
        });
  }

  @Test
  public void constructorBodyRuns() {
    assertMatchesJdk(
        () -> {
          Computed c = new Computed(5);
          return c.a * 100 + c.b;
        });
  }

  @Test
  public void unassignedFieldReadsBackAsZero() {
    assertMatchesJdk(
        "a field the constructor skips is cleared, not left as whatever was there",
        () -> {
          PartlyInitialised p = new PartlyInitialised(9);
          return p.set * 10 + p.left;
        });
  }

  @Test
  public void allocatedObjectPassedToCallee() {
    assertMatchesJdk(() -> manhattan(new Point(3, 4)));
  }

  @Test
  public void capturesArrayOfObjects() {
    Point[] ps = {new Point(1, 2), new Point(3, 4)};
    assertMatchesJdk(() -> ps[0].x + ps[1].y);
  }

  @Test
  public void mutatesSeveralFields() {
    Mixture m = new Mixture();
    OffloadRunnable r =
        () -> {
          m.i = 11;
          m.l = 22L;
          m.d = 3.5;
          m.z = true;
        };
    polyregion.javalang.Offloads.offload(r);
    assertEquals(11, m.i);
    assertEquals(22L, m.l);
    assertEquals(3.5, m.d, 0.0);
    assertEquals(true, m.z);
  }

  @Test
  public void capturesTwoObjects() {
    Point a = new Point(1, 2);
    Point b = new Point(10, 20);
    assertMatchesJdk(() -> a.x + b.y);
  }

  @Test
  public void objectPassedToStaticCallee() {
    Point p = new Point(3, 4);
    assertMatchesJdk(() -> manhattan(p));
  }

  static int manhattan(Point p) {
    return p.x + p.y;
  }

  @Test
  public void fieldDrivesALoop() {
    Point p = new Point(0, 5);
    assertMatchesJdk(
        () -> {
          int acc = 0;
          for (int i = 0; i < p.y; i++) acc += i;
          return acc;
        });
  }

  @Test
  public void writesBackThroughCallee() {
    Point p = new Point(1, 1);
    OffloadRunnable r = () -> bump(p);
    polyregion.javalang.Offloads.offload(r);
    assertEquals(2, p.x);
    assertEquals(3, p.y);
  }

  static void bump(Point p) {
    p.x = p.x + 1;
    p.y = p.y + 2;
  }

  @Test
  public void calleeWritesThroughArrayElement() {
    Point[] ps = {new Point(1, 1), new Point(7, 7)};
    OffloadRunnable r = () -> bump(ps[0]);
    polyregion.javalang.Offloads.offload(r);
    assertEquals(2, ps[0].x);
    assertEquals(3, ps[0].y);
    assertEquals(7, ps[1].x);
    assertEquals(7, ps[1].y);
  }

  @Test
  public void calleeWritesThroughEveryArrayElement() {
    Point[] ps = {new Point(1, 1), new Point(7, 7), new Point(20, 20)};
    OffloadRunnable r =
        () -> {
          for (int i = 0; i < 3; i++) bump(ps[i]);
        };
    polyregion.javalang.Offloads.offload(r);
    assertEquals(2, ps[0].x);
    assertEquals(3, ps[0].y);
    assertEquals(8, ps[1].x);
    assertEquals(9, ps[1].y);
    assertEquals(21, ps[2].x);
    assertEquals(22, ps[2].y);
  }

  static void bumpTwice(Point p) {
    bump(p);
    bump(p);
  }

  @Test
  public void nestedCalleeWritesThroughArrayElement() {
    Point[] ps = {new Point(1, 1)};
    OffloadRunnable r = () -> bumpTwice(ps[0]);
    polyregion.javalang.Offloads.offload(r);
    assertEquals(3, ps[0].x);
    assertEquals(5, ps[0].y);
  }

  static int readAndBump(Point p) {
    int before = p.x;
    p.x += 5;
    return before * 10 + p.x;
  }

  @Test
  public void calleeReadsAndWritesThroughArrayElement() {
    Point[] ps = {new Point(4, 0)};
    int[] out = new int[1];
    OffloadRunnable r =
        () -> {
          out[0] = readAndBump(ps[0]) * 100 + ps[0].x;
        };
    polyregion.javalang.Offloads.offload(r);
    assertEquals(4909, out[0]);
    assertEquals(9, ps[0].x);
  }

  static void bumpBy(Point p, int by) {
    p.x += by;
  }

  static int reassignFirst(Point[] ps) {
    ps[0] = ps[1];
    return 1;
  }

  @Test
  public void passesTheElementReadBeforeALaterArgumentReassignsItsSlot() {
    Point u = new Point(1, 1);
    Point v = new Point(5, 5);
    Point[] ps = {u, v};
    OffloadRunnable r = () -> bumpBy(ps[0], reassignFirst(ps));
    polyregion.javalang.Offloads.offload(r);
    assertEquals(2, u.x);
    assertEquals(5, v.x);
    assertSame(v, ps[0]);
    assertSame(v, ps[1]);
  }

  @Test
  public void refusesEvaluationOrderThatReassignsAPackedElement() {
    Fixed[] fs = {new Fixed(2), new Fixed(3)};
    assertRejected(
        "an object element followed by a call argument", () -> plus(fs[0], reassignFixed(fs)));
  }

  @Test
  public void keepsElementIdentityOnReadBack() {
    Point a = new Point(1, 2);
    Point b = new Point(3, 4);
    Point[] ps = {a, b};
    OffloadRunnable r =
        () -> {
          ps[0].x += 10;
          ps[1].y += 20;
        };
    polyregion.javalang.Offloads.offload(r);
    assertSame(a, ps[0]);
    assertSame(b, ps[1]);
    assertEquals(11, a.x);
    assertEquals(24, b.y);
  }

  @Test
  public void oneObjectInTwoSlotsIsOneObject() {
    Point u = new Point(1, 1);
    Point[] ps = {u, u};
    int[] out = new int[1];
    OffloadRunnable r =
        () -> {
          ps[0].x = 7;
          out[0] = ps[1].x * 10 + (ps[0] == ps[1] ? 1 : 0);
        };
    polyregion.javalang.Offloads.offload(r);
    assertEquals(71, out[0]);
    assertEquals(7, u.x);
    assertSame(u, ps[0]);
    assertSame(u, ps[1]);
  }

  @Test
  public void reassignedSlotLeavesTheSurvivingAlias() {
    Point u = new Point(1, 1);
    Point v = new Point(5, 5);
    Point[] ps = {u, v};
    int[] out = new int[1];
    OffloadRunnable r =
        () -> {
          Point t = ps[0];
          ps[0] = ps[1];
          t.x = 9;
          out[0] = ps[0].x * 100 + t.x;
        };
    polyregion.javalang.Offloads.offload(r);
    assertEquals(509, out[0]);
    assertEquals(9, u.x);
    assertEquals(5, v.x);
    assertSame(v, ps[0]);
    assertSame(v, ps[1]);
  }

  @Test
  public void swapsElementsThroughALocal() {
    Point u = new Point(1, 1);
    Point v = new Point(5, 5);
    Point[] ps = {u, v};
    OffloadRunnable r =
        () -> {
          Point t = ps[0];
          ps[0] = ps[1];
          ps[1] = t;
        };
    polyregion.javalang.Offloads.offload(r);
    assertSame(v, ps[0]);
    assertSame(u, ps[1]);
  }

  @Test
  public void keepsAnElementReadAcrossALaterIndexChange() {
    Point u = new Point(1, 1);
    Point v = new Point(5, 5);
    Point[] ps = {u, v};
    OffloadRunnable r =
        () -> {
          int i = 0;
          Point t = ps[i];
          i = 1;
          t.x = 7 + i;
        };
    polyregion.javalang.Offloads.offload(r);
    assertEquals(8, u.x);
    assertEquals(5, v.x);
  }

  @Test
  public void writesThroughAConditionalElement() {
    Point u = new Point(1, 1);
    Point v = new Point(5, 5);
    Point[] ps = {u, v};
    OffloadRunnable r =
        () -> {
          Point t = ps[0].x > 0 ? ps[1] : ps[0];
          t.y = 30;
        };
    polyregion.javalang.Offloads.offload(r);
    assertEquals(30, v.y);
    assertEquals(1, u.y);
  }

  static final class Tally {
    int n;

    void add(int k) {
      n += k;
    }
  }

  @Test
  public void callsAMutatingMethodOnAnElement() {
    Tally[] ts = {new Tally(), new Tally()};
    Tally first = ts[0];
    OffloadRunnable r =
        () -> {
          for (Tally t : ts) t.add(3);
          ts[1].add(4);
        };
    polyregion.javalang.Offloads.offload(r);
    assertSame(first, ts[0]);
    assertEquals(3, ts[0].n);
    assertEquals(7, ts[1].n);
  }

  @Test
  public void refusesStoringANewObjectIntoASharedSlot() {
    Point[] ps = {new Point(1, 1)};
    assertRejected(
        "only a reference read from an array element",
        () -> {
          ps[0] = new Point(9, 9);
          return 0;
        });
  }

  static final class Fixed {
    final int x;

    Fixed(int x) {
      this.x = x;
    }
  }

  static int reassignFixed(Fixed[] fs) {
    fs[0] = fs[1];
    return 1;
  }

  static int plus(Fixed f, int k) {
    return f.x + k;
  }

  @Test
  public void keepsImmutableElementsPacked() {
    Fixed[] fs = {new Fixed(2), new Fixed(3)};
    assertMatchesJdk(() -> fs[0].x * 10 + fs[1].x);
    assertRejected(
        "an object element followed by a call argument", () -> plus(fs[0], reassignFixed(fs)));
  }

  static void overwritePrimitive(int x) {
    x = 99;
  }

  @Test
  public void calleeKeepsPrimitiveArgumentByValue() {
    int a = 3;
    int[] out = new int[1];
    OffloadRunnable r =
        () -> {
          overwritePrimitive(a);
          out[0] = a;
        };
    polyregion.javalang.Offloads.offload(r);
    assertEquals(3, out[0]);
  }

  @Test
  public void writesElementsOfObjectArray() {
    Point[] ps = {new Point(1, 1), new Point(2, 2)};
    OffloadRunnable r =
        () -> {
          for (int i = 0; i < 2; i++) ps[i].x = ps[i].x * 10;
        };
    polyregion.javalang.Offloads.offload(r);
    assertEquals(10, ps[0].x);
    assertEquals(20, ps[1].x);
  }

  @Test
  public void readsObjectArrayHeldInAField() {
    Bag bag = new Bag(new Point[] {new Point(1, 2), new Point(3, 4)});
    assertMatchesJdk(() -> bag.ps[0].x + bag.ps[1].y);
  }

  @Test
  public void writesElementsOfAnObjectArrayHeldInAField() {
    Bag bag = new Bag(new Point[] {new Point(1, 1), new Point(2, 2)});
    OffloadRunnable r =
        () -> {
          for (int i = 0; i < 2; i++) bag.ps[i].x = bag.ps[i].x * 10;
        };
    polyregion.javalang.Offloads.offload(r);
    assertEquals(10, bag.ps[0].x);
    assertEquals(20, bag.ps[1].x);
  }

  @Test
  public void readsPrimitiveArrayHeldInAField() {
    Row row = new Row(new int[] {5, 6, 7});
    assertMatchesJdk(() -> row.xs[0] + row.xs[2]);
  }

  @Test
  public void writesElementsOfAPrimitiveArrayHeldInAField() {
    Row row = new Row(new int[] {1, 2, 3});
    OffloadRunnable r =
        () -> {
          for (int i = 0; i < 3; i++) row.xs[i] = row.xs[i] * 10;
        };
    polyregion.javalang.Offloads.offload(r);
    assertArrayEquals(new int[] {10, 20, 30}, row.xs);
  }

  @Test
  public void emptyObjectArrayReportsZeroLength() {
    Point[] ps = new Point[0];
    assertMatchesJdk(() -> ps.length);
  }

  @Test
  public void emptyObjectArrayIsNotNull() {
    Point[] ps = new Point[0];
    assertMatchesJdk("an empty array is not a null one", () -> ps != null ? 1 : 0);
  }

  @Test
  public void rejectsNullElementOfAnObjectArray() {
    Point[] ps = new Point[2];
    try {
      polyregion.javalang.Offloads.offload(() -> ps.length);
      org.junit.Assert.fail("expected a null element to be rejected");
    } catch (MarshalException e) {
      org.junit.Assert.assertTrue(
          String.valueOf(e.getMessage()), String.valueOf(e.getMessage()).contains("null"));
    }
  }

  @Test
  public void emptyObjectArrayGuardsIndexing() {
    Point[] ps = new Point[0];
    assertMatchesJdk(() -> ps.length == 0 ? 7 : ps[0].x);
  }

  @Test
  public void callsInstanceMethodOnCapture() {
    Counter c = new Counter(5);
    assertMatchesJdk(() -> c.doubled());
  }

  static final class Counter {
    int n;

    Counter(int n) {
      this.n = n;
    }

    int doubled() {
      return n * 2;
    }
  }

  @Test
  public void kernelLocalAliasesStayAliased() {
    assertEquals(
        Integer.valueOf(6),
        offload(
            () -> {
              Point p = new Point(1, 0);
              Point a = p;
              Point b = p;
              a.x += 5;
              return b.x;
            }));
  }

  private static final String CodecPrefix =
      "polyregion_StructTest_lambda_constructsNestedObjectInKernel";

  private static Codec generated(int index, Codecs codecs) throws Exception {
    java.io.File src =
        new java.io.File(
            StructTest.class.getProtectionDomain().getCodeSource().getLocation().toURI());
    java.util.List<String> names = new java.util.ArrayList<>();
    if (src.isDirectory()) {
      String[] listed = new java.io.File(src, "polyregion").list();
      if (listed != null) names.addAll(java.util.Arrays.asList(listed));
    } else {
      try (java.util.jar.JarFile jar = new java.util.jar.JarFile(src)) {
        java.util.Enumeration<java.util.jar.JarEntry> entries = jar.entries();
        while (entries.hasMoreElements()) {
          String name = entries.nextElement().getName();
          if (name.startsWith("polyregion/") && name.indexOf('/', 11) < 0)
            names.add(name.substring(11));
        }
      }
    }
    String suffix = "$Codec$" + index + ".class";
    for (String name : names)
      if (name.startsWith(CodecPrefix) && name.endsWith(suffix)) {
        String fqcn = "polyregion." + name.substring(0, name.length() - ".class".length());
        return (Codec) Class.forName(fqcn).getConstructor(Codecs.class).newInstance(codecs);
      }
    throw new AssertionError("No generated codec " + CodecPrefix + suffix);
  }

  @Test
  public void generatedConstructRebuildsHostObjectWithNestedField() throws Exception {
    TypeLayout point =
        new TypeLayout(
            "polyregion.StructTest$Point",
            Point.class.getName(),
            8,
            4,
            -1,
            -1,
            new TypeLayout.Field[] {
              new TypeLayout.Field("x", "I", TypeLayout.Kind.PRIM, 0, 4, ""),
              new TypeLayout.Field("y", "I", TypeLayout.Kind.PRIM, 4, 4, "")
            });
    TypeLayout nested =
        new TypeLayout(
            "polyregion.StructTest$Nested",
            Nested.class.getName(),
            16,
            4,
            -1,
            -1,
            new TypeLayout.Field[] {
              new TypeLayout.Field(
                  "a", "Lpolyregion/StructTest$Point;", TypeLayout.Kind.STRUCT, 0, 8, point.name),
              new TypeLayout.Field(
                  "b", "Lpolyregion/StructTest$Point;", TypeLayout.Kind.STRUCT, 8, 8, point.name)
            });
    Codecs codecs = Codecs.decode(TypeLayout.encodeAll(List.of(point, nested)));
    Codec nestedCodec = generated(0, codecs);
    Codec pointCodec = generated(1, codecs);
    codecs.add(nestedCodec);
    codecs.add(pointCodec);

    Marshal m = Marshal.inPlace(null, codecs, null);
    ByteBuffer bytes = Marshal.allocate(nested.size);
    nestedCodec.write(m, new Nested(new Point(1, 2), new Point(3, 4)), bytes, 0);

    Nested rebuilt = (Nested) codecs.construct(m, nested.name, bytes, 0);
    assertEquals(1, rebuilt.a.x);
    assertEquals(2, rebuilt.a.y);
    assertEquals(3, rebuilt.b.x);
    assertEquals(4, rebuilt.b.y);
  }

  @Test
  public void constructRefusesAnInnerClassWithoutItsOuter() {
    TypeLayout layout =
        new TypeLayout(
            "Inner",
            Inner.class.getName(),
            4,
            4,
            -1,
            -1,
            new TypeLayout.Field[] {
              new TypeLayout.Field("k", "I", TypeLayout.Kind.PRIM, 0, 4, "", true)
            });
    Codecs codecs = Codecs.decode(TypeLayout.encodeAll(List.of(layout)));
    Marshal m = Marshal.inPlace(null, codecs, null);
    MarshalException e =
        org.junit.Assert.assertThrows(
            MarshalException.class, () -> codecs.construct(m, layout.name, Marshal.allocate(4), 0));
    assertEquals(true, e.getMessage().contains("outer instance is unknown"));
  }
}
