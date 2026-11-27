package polyregion

import polyregion.jvm.compiler as ct
import polyregion.jvm.runtime as rt
import polyregion.jvm.twin.{FieldAccess, GeneratedTwin, Layout, Marshal, ReflectiveTwin, TwinException, Twins}
import polyregion.jvm.twin.Layout.{Field, Kind}

import java.nio.{ByteBuffer, ByteOrder}
import scala.jdk.CollectionConverters.*

object TwinSuite {
  class Expanded {
    private val a = 7
    def viaLocal: Int = {
      class Reader { def get: Int = a }
      Reader().get
    }
  }
  class Twice {
    private val a = 1
    def viaLocal: Int = {
      class Reader { def get: Int = a }
      Reader().get
    }
  }
  class TwiceMore extends Twice {
    private val a = 2
    def more: Int = {
      class Reader { def get: Int = a }
      Reader().get
    }
  }

  val HostKind: Int        = 1
  val ObjectFmt: Int       = 2
  val ManagedKind: Int     = 2
  val FallbackArch: String = "sm_80"

  class Prims(
      var b: Byte,
      var s: Short,
      var c: Char,
      var i: Int,
      var j: Long,
      var f: Float,
      var d: Double,
      var z: Boolean
  )
  class Inner(var a: Float, var b: Double)
  class Outer(var id: Int, var inner: Inner, var tail: Long)
  class Holder(var items: Array[Inner], var ints: Array[Int], var more: Array[Int])
  class Grid(var rows: Array[Array[Int]])
  class Tagged(var x: Int)
  class Node(var children: Array[Node])
  class Link(var next: Link)
  class Pair2(var a: Inner, var b: Inner)
  class Fixed(val x: Int)
  class Wrong(var items: Array[Prims])
  class Wide(var xs: Array[Long])
  class Beacon(var code: Int, var lit: Boolean)
  final class BeaconTwin(layout: Layout, twins: Twins) extends GeneratedTwin(layout, twins) {
    def write(m: Marshal, root: AnyRef, dst: ByteBuffer, at: Int): Unit = {
      val b = root.asInstanceOf[Beacon]
      dst.putInt(at + offsets(0), b.code)
      dst.put(at + offsets(1), if (b.lit) 1.toByte else 0.toByte)
      putTag(root, dst, at)
    }
    def read(m: Marshal, root: AnyRef, src: ByteBuffer, at: Int): Unit = {
      val b = root.asInstanceOf[Beacon]
      b.code = src.getInt(at + offsets(0))
      b.lit = GeneratedTwin.getBool(src, at + offsets(1))
    }
  }

  class Good(var x: Int, var y: Int)
  class Bad(var z: Long, var w: Long)
  class DriftHolder(var inner: Object)
  class WrongPrim(var x: Float)

  def prim(name: String, offset: Int, size: Int, descriptor: String) =
    Field(name, descriptor, Kind.PRIM, offset, size, "")

  val primsLayout: Layout = Layout(
    "Prims",
    classOf[Prims].getName,
    48,
    8,
    -1,
    -1,
    Array(
      prim("b", 0, 1, "B"),
      prim("s", 2, 2, "S"),
      prim("c", 4, 2, "C"),
      prim("i", 8, 4, "I"),
      prim("j", 16, 8, "J"),
      prim("f", 24, 4, "F"),
      prim("d", 32, 8, "D"),
      prim("z", 40, 1, "Z")
    )
  )
  val innerLayout: Layout = Layout(
    "Inner",
    classOf[Inner].getName,
    16,
    8,
    -1,
    -1,
    Array(prim("a", 0, 4, "F"), prim("b", 8, 8, "D"))
  )
  val outerLayout: Layout = Layout(
    "Outer",
    classOf[Outer].getName,
    32,
    8,
    -1,
    -1,
    Array(
      prim("id", 0, 4, "I"),
      Field("inner", "", Kind.STRUCT, 8, 16, "Inner"),
      prim("tail", 24, 8, "J")
    )
  )
  val holderLayout: Layout = Layout(
    "Holder",
    classOf[Holder].getName,
    24,
    8,
    -1,
    -1,
    Array(
      Field("items", "", Kind.ARRAY, 0, 8, "Inner"),
      Field("ints", "", Kind.ARRAY, 8, 8, ""),
      Field("more", "", Kind.ARRAY, 16, 8, "")
    )
  )
  val gridLayout: Layout =
    Layout("Grid", classOf[Grid].getName, 8, 8, -1, -1, Array(Field("rows", "", Kind.ARRAY, 0, 8, "")))
  val taggedLayout: Layout = Layout("Tagged", classOf[Tagged].getName, 8, 4, 4, 7, Array(prim("x", 0, 4, "I")))

  def layout(name: String, cls: Class[?], size: Int, fields: Field*): Layout =
    Layout(name, cls.getName, size, 8, -1, -1, fields.toArray)

  def ref(name: String, offset: Int, element: String, kind: Kind = Kind.ARRAY): Field =
    Field(name, "", kind, offset, 8, element)

  val nodeLayout: Layout = layout("Node", classOf[Node], 8, ref("children", 0, "Node"))
  val linkLayout: Layout = layout("Link", classOf[Link], 8, ref("next", 0, "Link", Kind.STRUCT))
  val pair2Layout: Layout = layout(
    "Pair2",
    classOf[Pair2],
    32,
    Field("a", "", Kind.STRUCT, 0, 16, "Inner"),
    Field("b", "", Kind.STRUCT, 16, 16, "Inner")
  )
  val fixedLayout: Layout = layout("Fixed", classOf[Fixed], 4, prim("x", 0, 4, "I"))
  val wrongLayout: Layout = layout("Wrong", classOf[Wrong], 8, ref("items", 0, "Inner"))
  val wideLayout: Layout  = layout("Wide", classOf[Wide], 8, Field("xs", "[I", Kind.ARRAY, 0, 8, ""))
  val beaconLayout: Layout =
    Layout("Beacon", classOf[Beacon].getName, 12, 4, 8, 42, Array(prim("code", 0, 4, "I"), prim("lit", 4, 1, "Z")))

  val goodLayout: Layout = layout("Good", classOf[Good], 8, prim("x", 0, 4, "I"), prim("y", 4, 4, "I"))
  val badLayout: Layout  = layout("Bad", classOf[Bad], 16, prim("z", 0, 8, "J"), prim("w", 8, 8, "J"))
  val driftHolderLayout: Layout = layout(
    "DriftHolder",
    classOf[DriftHolder],
    8,
    Field("inner", "", Kind.STRUCT, 0, 8, "Good")
  )

  val cellInnerLayout: Layout =
    Layout(
      "CellInner",
      classOf[Inner].getName,
      16,
      8,
      -1,
      -1,
      Array(prim("a", 0, 4, "F"), prim("b", 8, 8, "D")),
      needsCells = true
    )
  val cellNodeLayout: Layout =
    Layout(
      "CellNode",
      classOf[Node].getName,
      8,
      8,
      -1,
      -1,
      Array(ref("children", 0, "CellNode")),
      needsCells = true
    )
  val immutableGoodLayout: Layout =
    Layout(
      "Good",
      classOf[Good].getName,
      8,
      8,
      -1,
      -1,
      Array(
        Field("x", "I", Kind.PRIM, 0, 4, "", true),
        Field("y", "I", Kind.PRIM, 4, 4, "", true)
      )
    )

  val all: List[Layout] = List(primsLayout, innerLayout, outerLayout, holderLayout, gridLayout, taggedLayout)
}

class TwinSuite extends munit.FunSuite {
  import TwinSuite.*

  private case class Row(label: String, device: Option[rt.DeviceInfo], target: ct.Target, arch: String)

  private val rows = {
    val devices = rt.Context.platforms().flatMap(_.devices)
    val host = Row(
      "host",
      devices.find(d => d.platformKind == HostKind && d.moduleFormat == ObjectFmt),
      ct.Target.LLVM_HOST,
      "native"
    )
    val nvidia = devices.find(d => d.platformKind == ManagedKind && d.cudaArchitectureMajor > 0)
    List(
      host,
      Row(
        "nvidia",
        nvidia,
        ct.Target.LLVM_NVPTX64,
        nvidia.fold(FallbackArch)(d => s"sm_${d.cudaArchitectureMajor}${d.cudaArchitectureMinor}")
      )
    )
  }

  private def twins(layouts: List[Layout] = all) = Twins(
    java.util.HashMap(layouts.map(l => l.className -> l).toMap.asJava)
  )

  private class Fixture(val ctx: rt.Context) {
    val queue = ctx.queue()
    def device(pointer: Long, bytes: Int): ByteBuffer = {
      val b = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder)
      ctx.copyFromDevice(pointer, b, bytes)
      b
    }
    def poke(pointer: Long, at: Int, write: ByteBuffer => Unit, bytes: Int): Unit = {
      val b = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder)
      write(b)
      ctx.copyToDevice(b, pointer + at, bytes)
    }
  }

  private def withRow(row: Row)(f: Fixture => Unit): Unit = row.device match {
    case None => assume(false, s"no ${row.label} device in the catalogue")
    case Some(device) =>
      val ctx = rt.Context.create(device)
      try f(Fixture(ctx))
      finally ctx.close()
  }

  test("layouts round trip through their text encoding") {
    val decoded = Layout.decodeAll(Layout.encodeAll(all.asJava))
    assertEquals(decoded.size, all.size)
    all.foreach { l =>
      val d = decoded.get(l.name)
      assertEquals(d.encode, l.encode)
      assertEquals(d.fields.map(_.toString).toList, l.fields.map(_.toString).toList)
    }
    val awkward = Layout("a:b,c~d|e@f;g", "x.Y", 4, 4, -1, -1, Array(Field("n@m:o", "[Lx/Y;", Kind.ARRAY, 0, 8, "x:y")))
    assertEquals(Layout.decode(awkward.encode).encode, awkward.encode)
    assertEquals(Layout.decode(awkward.encode).fields.head.name, "n@m:o")
  }

  test("an unknown layout encoding is rejected") {
    intercept[TwinException](Layout.decodeAll("TL9~x"))
  }

  rows.foreach { row =>
    test(s"[${row.label}] primitives round trip") {
      withRow(row) { fx =>
        val p = Prims(1, 2, 'c', 4, 5L, 6f, 7.0, true)
        val m = Marshal(fx.queue, twins())
        try {
          val ptr = m.instance(p)
          val img = fx.device(ptr, 48)
          assertEquals((img.get(0), img.getShort(2), img.getChar(4), img.getInt(8)), (1.toByte, 2.toShort, 'c', 4))
          assertEquals((img.getLong(16), img.getFloat(24), img.getDouble(32), img.get(40)), (5L, 6f, 7.0, 1.toByte))
          fx.poke(ptr, 8, _.putInt(0, 40).putLong(8, 50L), 16)
          fx.poke(ptr, 40, _.put(0, 0.toByte), 1)
          m.settle()
          assertEquals((p.i, p.j, p.z, p.b, p.d), (40, 50L, false, 1.toByte, 7.0))
        } finally m.close()
      }
    }

    test(s"[${row.label}] nested structs sit inline and update in place") {
      withRow(row) { fx =>
        val o     = Outer(9, Inner(1.5f, 2.5), 77L)
        val inner = o.inner
        val m     = Marshal(fx.queue, twins())
        try {
          val ptr = m.instance(o)
          val img = fx.device(ptr, 32)
          assertEquals((img.getInt(0), img.getFloat(8), img.getDouble(16), img.getLong(24)), (9, 1.5f, 2.5, 77L))
          fx.poke(ptr, 8, _.putFloat(0, 3.5f).putDouble(8, 4.5), 16)
          m.settle()
          assert(o.inner eq inner)
          assertEquals((o.inner.a, o.inner.b, o.id, o.tail), (3.5f, 4.5, 9, 77L))
        } finally m.close()
      }
    }

    test(s"[${row.label}] arrays of structs, primitives and rows hold device pointers") {
      withRow(row) { fx =>
        val items = Array(Inner(1f, 2.0), Inner(3f, 4.0), Inner(5f, 6.0))
        val h     = Holder(items, Array(10, 20, 30), Array(7))
        val g     = Grid(Array(Array(1, 2), Array(3, 4, 5)))
        val m     = Marshal(fx.queue, twins())
        try {
          val hp   = m.instance(h)
          val gp   = m.instance(g)
          val img  = fx.device(hp, 24)
          val ip   = img.getLong(0)
          val ints = fx.device(img.getLong(8), 12)
          assertEquals((ints.getInt(0), ints.getInt(4), ints.getInt(8)), (10, 20, 30))
          val elems = fx.device(ip, 48)
          assertEquals((elems.getFloat(16), elems.getDouble(24)), (3f, 4.0))
          val table = fx.device(fx.device(gp, 8).getLong(0), 16)
          val row1  = fx.device(table.getLong(8), 12)
          assertEquals((row1.getInt(0), row1.getInt(8)), (3, 5))

          fx.poke(ip, 32, _.putFloat(0, 9f), 4)
          fx.poke(img.getLong(8), 4, _.putInt(0, 99), 4)
          fx.poke(table.getLong(8), 0, _.putInt(0, 33), 4)
          m.settle()
          assertEquals(items(2).a, 9f)
          assertEquals(h.ints.toList, List(10, 99, 30))
          assertEquals(g.rows.map(_.toList).toList, List(List(1, 2), List(33, 4, 5)))
        } finally m.close()
      }
    }

    test(s"[${row.label}] an array reachable twice is staged once") {
      withRow(row) { fx =>
        val shared = Array(1, 2, 3, 4)
        val a      = Holder(Array.empty[Inner], shared, shared)
        val b      = Holder(Array.empty[Inner], shared, Array(9))
        val m      = Marshal(fx.queue, twins())
        try {
          val ap = m.instance(a)
          val bp = m.instance(b)
          val ai = fx.device(ap, 24)
          val bi = fx.device(bp, 24)
          assertEquals(ai.getLong(8), ai.getLong(16))
          assertEquals(ai.getLong(8), bi.getLong(8))
          assertNotEquals(bi.getLong(16), bi.getLong(8))
          assertEquals(m.instance(a), ap)
          assertEquals(m.stagedBuffers, 6)
          fx.poke(ai.getLong(8), 12, _.putInt(0, 44), 4)
          m.settle()
          assertEquals(shared.toList, List(1, 2, 3, 44))
        } finally m.close()
      }
    }

    test(s"[${row.label}] the dispatch tag is written at its offset") {
      withRow(row) { fx =>
        val m = Marshal(fx.queue, twins())
        try {
          val img = fx.device(m.instance(Tagged(5)), 8)
          assertEquals((img.getInt(0), img.getInt(4)), (5, 7))
        } finally m.close()
      }
    }

    test(s"[${row.label}] a hand-written generated twin writes, tags and reads back") {
      withRow(row) { fx =>
        val registry = twins(List(beaconLayout))
        registry.add(BeaconTwin(beaconLayout, registry))
        val b = Beacon(9, lit = true)
        val m = Marshal(fx.queue, registry)
        try {
          val ptr = m.instance(b)
          val img = fx.device(ptr, 12)
          assertEquals((img.getInt(0), img.get(4) != 0, img.getInt(8)), (9, true, 42))
          fx.poke(ptr, 0, _.putInt(0, 11), 4)
          fx.poke(ptr, 4, _.put(0, 0.toByte), 1)
          m.settle()
          assertEquals((b.code, b.lit), (11, false))
        } finally m.close()
      }
    }

    test(s"[${row.label}] close releases every staged buffer") {
      withRow(row) { fx =>
        val before = fx.queue.stats().releases
        val m      = Marshal(fx.queue, twins())
        try m.instance(Holder(Array(Inner(1f, 2.0)), Array(1), Array(2)))
        finally m.close()
        assertEquals(m.stagedBuffers, 0)
        assertEquals(fx.queue.stats().releases - before, if (fx.ctx.sharedAddressSpace) 0L else 4L)
      }
    }

    test(s"[${row.label}] a null nested object and a mixed array are rejected") {
      withRow(row) { fx =>
        val m = Marshal(fx.queue, twins())
        try {
          val e = intercept[TwinException](m.instance(Outer(1, null, 2L)))
          assert(e.getMessage.contains("is null"), e.getMessage)
          val h =
            intercept[TwinException](m.array(Array[AnyRef](Inner(1f, 1.0), Prims(1, 1, 'a', 1, 1L, 1f, 1.0, true))))
          assert(h.getMessage.contains("one concrete type"), h.getMessage)
        } finally m.close()
      }
    }
  }

  rows.foreach { row =>
    test(s"[${row.label}] readBack copies one staged array and settle copies the rest") {
      withRow(row) { fx =>
        val a = Array(1, 2)
        val b = Array(3, 4)
        val m = Marshal(fx.queue, twins())
        try {
          val ap = m.array(a)
          val bp = m.array(b)
          fx.poke(ap, 0, _.putInt(0, 10), 4)
          fx.poke(bp, 0, _.putInt(0, 30), 4)
          m.sync()
          m.readBack(a)
          assertEquals((a.toList, b.toList), (List(10, 2), List(3, 4)))
          m.settle()
          assertEquals(b.toList, List(30, 4))
        } finally m.close()
      }
    }
  }

  rows.foreach { row =>
    test(s"[${row.label}] a cyclic graph through an array is rejected naming the field") {
      withRow(row) { fx =>
        val n = Node(null)
        n.children = Array(n)
        val m = Marshal(fx.queue, twins(List(nodeLayout)))
        try {
          val e = intercept[TwinException](m.instance(n))
          assert(e.getMessage.contains("children"), e.getMessage)
          assert(e.getMessage.contains("Cyclic"), e.getMessage)
        } finally m.close()
      }
    }

    test(s"[${row.label}] a cyclic graph through an inline object is rejected naming the field") {
      withRow(row) { fx =>
        val l = Link(null)
        l.next = l
        val m = Marshal(fx.queue, twins(List(linkLayout)))
        try {
          val e = intercept[TwinException](m.instance(l))
          assert(e.getMessage.contains("next"), e.getMessage)
          assert(e.getMessage.contains("Cyclic"), e.getMessage)
        } finally m.close()
      }
    }

    test(s"[${row.label}] cell staging keeps one host instance for the same object in two slots") {
      withRow(row) { fx =>
        val shared = Inner(1f, 2.0)
        val cells  = Array(shared, shared)
        val m      = Marshal(fx.queue, twins(List(cellInnerLayout)))
        try {
          val base = m.array(cells)
          assertEquals(m.pointerOf(cells(0), 0L), m.pointerOf(cells(1), 0L))
          val cell = m.pointerOf(shared, 0L)
          assert(cell != 0L && cell != base)
          fx.poke(cell, 0, _.putFloat(0, 9f), 4)
          m.settle()
          assertEquals(shared.a, 9f)
          assert(cells(0) eq cells(1))
          assert(cells(0) eq shared)
        } finally m.close()
      }
    }

    test(s"[${row.label}] cell staging closes a cycle through an array") {
      withRow(row) { fx =>
        val n = Node(null)
        n.children = Array(n)
        val m = Marshal(fx.queue, twins(List(cellNodeLayout)))
        try {
          assert(m.instance(n) != 0L)
          m.settle()
          assert(n.children(0) eq n)
        } finally m.close()
      }
    }

    test(s"[${row.label}] a slot reassignment leaves a surviving alias on its original cell") {
      withRow(row) { fx =>
        val a     = Inner(1f, 2.0)
        val b     = Inner(3f, 4.0)
        val cells = Array(a, b)
        val m     = Marshal(fx.queue, twins(List(cellInnerLayout)))
        try {
          val slots = m.array(cells)
          val pa    = m.pointerOf(a, 0L)
          val pb    = m.pointerOf(b, 0L)
          assert(pa != pb)
          fx.poke(slots, 0, _.putLong(0, pb), 8)
          fx.poke(pa, 0, _.putFloat(0, 77f), 4)
          m.settle()
          assert(cells(0) eq b)
          assert(cells(1) eq b)
          assertEquals(a.a, 77f)
        } finally m.close()
      }
    }

    test(s"[${row.label}] a capture staged before the array keeps its identity on readback") {
      withRow(row) { fx =>
        val a     = Inner(1f, 2.0)
        val cells = Array(a)
        val m     = Marshal(fx.queue, twins(List(cellInnerLayout)))
        try {
          val captured = m.instance(a)
          val slots    = m.array(cells)
          assert(slots != captured)
          fx.poke(captured, 0, _.putFloat(0, 33f), 4)
          m.settle()
          assertEquals(a.a, 33f)
          assert(cells(0) eq a)
        } finally m.close()
      }
    }

    test(s"[${row.label}] mutable objects in an array of another element type are rejected") {
      withRow(row) { fx =>
        val m = Marshal(fx.queue, twins(List(cellInnerLayout)))
        try {
          val e = intercept[TwinException](m.array(Array[AnyRef](Inner(1f, 2.0))))
          assert(e.getMessage.contains("exactly its element type"), e.getMessage)
        } finally m.close()
      }
    }

    test(s"[${row.label}] an immutable element stays packed at its declared layout") {
      withRow(row) { fx =>
        val good  = Good(11, 22)
        val items = Array[AnyRef](good)
        val m     = Marshal(fx.queue, twins(List(immutableGoodLayout)))
        try {
          val base = m.array(items)
          assertEquals(immutableGoodLayout.size, 8)
          assertEquals(m.pointerOf(good, 0L), base)
          val img = fx.device(base, 8)
          assertEquals((img.getInt(0), img.getInt(4)), (11, 22))
        } finally m.close()
      }
    }

    test(s"[${row.label}] an inline object reached through two parents is rejected") {
      withRow(row) { fx =>
        val shared = Inner(1f, 2.0)
        val m      = Marshal(fx.queue, twins(List(pair2Layout, innerLayout)))
        try {
          val e = intercept[TwinException](m.instance(Pair2(shared, shared)))
          assert(e.getMessage.contains("more than once"), e.getMessage)
        } finally m.close()
      }
    }

    test(s"[${row.label}] settle reads into the child captured at write time") {
      withRow(row) { fx =>
        val captured = Inner(1f, 2.0)
        val o        = Outer(1, captured, 3L)
        val m        = Marshal(fx.queue, twins())
        try {
          val ptr = m.instance(o)
          o.inner = Inner(0f, 0.0)
          val replacement = o.inner
          fx.poke(ptr, 8, _.putFloat(0, 7f), 4)
          m.settle()
          assertEquals(captured.a, 7f)
          assert(o.inner eq replacement)
          assertEquals(replacement.a, 0f)
        } finally m.close()
      }
    }

    test(s"[${row.label}] a closed marshal refuses further use and clears its state") {
      withRow(row) { fx =>
        val a = Array(1, 2)
        val m = Marshal(fx.queue, twins())
        try m.array(a)
        finally m.close()
        m.close()
        intercept[IllegalStateException](m.array(a))
        intercept[IllegalStateException](m.settle())
        intercept[IllegalStateException](m.readBack(a))
      }
    }

    test(s"[${row.label}] staging from a completion thread fails fast instead of deadlocking") {
      withRow(row) { fx =>
        val m       = Marshal(fx.queue, twins())
        val latch   = java.util.concurrent.CountDownLatch(1)
        val failure = java.util.concurrent.atomic.AtomicReference[Throwable]()
        val probe   = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder)
        try {
          fx.queue.invalidate(
            probe,
            _ => {
              try m.array(Array(1))
              catch { case t: Throwable => failure.set(t) }
              latch.countDown()
            }
          )
          assert(latch.await(10, java.util.concurrent.TimeUnit.SECONDS), "the completion thread deadlocked in Marshal")
          assert(failure.get.isInstanceOf[IllegalStateException], String.valueOf(failure.get))
        } finally {
          fx.queue.release(probe)
          m.close()
        }
      }
    }

    test(s"[${row.label}] an array field whose host element has another layout is rejected") {
      withRow(row) { _ =>
        val e = intercept[TwinException](twins(List(wrongLayout, innerLayout, primsLayout)).of(classOf[Wrong]))
        assert(e.getMessage.contains("Inner"), e.getMessage)
      }
    }
  }

  test("a final field the layout reads back is rejected, a read-only one is left alone") {
    val e = intercept[TwinException](twins(List(fixedLayout)).of(classOf[Fixed]))
    assert(e.getMessage.contains("final"), e.getMessage)
    val readOnly = Layout(
      "Fixed",
      classOf[Fixed].getName,
      4,
      4,
      -1,
      -1,
      Array(Field("x", "I", Kind.PRIM, 0, 4, "", true))
    )
    assertEquals(twins(List(readOnly)).of(classOf[Fixed]).layout.fields.head.readOnly, true)
    assertEquals(Layout.decode(readOnly.encode).fields.head.readOnly, true)
    assertEquals(Layout.decode(primsLayout.encode).fields.head.readOnly, false)
  }

  test("a primitive array field with a different host element type is rejected") {
    val e = intercept[TwinException](twins(List(wideLayout)).of(classOf[Wide]))
    assert(e.getMessage.contains("[J"), e.getMessage)
  }

  test("struct layouts derive array descriptors and element names") {
    val sdef = polyregion.ast.PolyAST.StructDef(
      polyregion.ast.PolyAST.Sym("Probe"),
      Nil,
      List(
        polyregion.ast.PolyAST.Named(
          "xs",
          polyregion.ast.PolyAST.Type.Ptr(polyregion.ast.PolyAST.Type.IntS32, polyregion.ast.PolyAST.Type.Space.Global)
        ),
        polyregion.ast.PolyAST.Named(
          "ys",
          polyregion.ast.PolyAST.Type.Ptr(polyregion.ast.PolyAST.Type.Float64, polyregion.ast.PolyAST.Type.Space.Global)
        )
      ),
      Nil
    )
    val compiler = ct.Compiler.create()
    val laid =
      try
        compiler.layoutOf(
          polyregion.ast.MsgPack.encode(polyregion.ast.CodeGen.structDefsVersioned(List(sdef))),
          ct.Options.of(ct.Target.LLVM_HOST, "native")
        )
      finally compiler.close()
    val derived = polyregion.twin.StructLayouts.of(sdef, laid.head)
    assertEquals(derived.fields.map(_.descriptor).toList, List("[I", "[D"))
  }

  test("duplicate layout names are rejected") {
    val e =
      intercept[TwinException](Layout.decodeAll(Layout.encodeAll(java.util.Arrays.asList(innerLayout, innerLayout))))
    assert(e.getMessage.contains("Duplicate"), e.getMessage)
  }

  test("corrupt layout text fails with a twin exception") {
    List("TL3~a:b:4:4:-1:-1::x@0:4:p:I:%0", "TL3~a:b:4:4:-1:-1::x:4:p:I:", "TL3~a:b:4:4:-1:-1::x@0:4::I:").foreach {
      text =>
        intercept[TwinException](Layout.decodeAll(text))
    }
  }

  test("a class without a layout is rejected with the known names") {
    val e = intercept[TwinException](twins(List(innerLayout)).of(classOf[Prims]))
    assert(e.getMessage.contains("No device layout for " + classOf[Prims].getName), e.getMessage)
  }

  private def mismatch(layout: Layout, cls: Class[?], expect: String): Unit = {
    val e = intercept[TwinException](ReflectiveTwin(layout, cls, Twins(java.util.HashMap())))
    assert(e.getMessage.contains(expect), e.getMessage)
  }

  test("a struct field holding a different layout is refused in strict mode") {
    withRow(rows.head) { fx =>
      val layouts = List(goodLayout, badLayout, driftHolderLayout)
      val twins   = Twins.decode(Layout.encodeAll(layouts.asJava))
      val holder  = new DriftHolder(new Bad(1L, 2L))
      val m       = Marshal.inPlace(fx.ctx, twins, null)
      try {
        val dst = ByteBuffer.allocate(8).order(ByteOrder.nativeOrder)
        java.util.Arrays.fill(dst.array(), 0x7f.toByte)
        val failure = intercept[TwinException](twins.of(classOf[DriftHolder]).write(m, holder, dst, 0))
        assert(failure.getMessage.contains("declares Good but holds a"), failure.getMessage)
        assert(dst.array().forall(_ == 0x7f.toByte), "the drifted field was written")
        m.child(holder, "inner", new Bad(3L, 4L))
        val readFailure = intercept[TwinException](twins.of(classOf[DriftHolder]).read(m, holder, dst, 0))
        assert(readFailure.getMessage.contains("declares Good but holds a"), readFailure.getMessage)
      } finally m.close()
    }
  }

  test("a generated twin stamps the dispatch tag of the runtime class") {
    val tw = twins(List(beaconLayout))
    tw.addTag(classOf[Beacon].getName, 99)
    val dst = ByteBuffer.allocate(12).order(ByteOrder.nativeOrder)
    new BeaconTwin(beaconLayout, tw).write(null, Beacon(1, true), dst, 0)
    assertEquals(dst.getInt(8), 99)
  }

  test("a same-size type drift is refused") {
    val layout = Layout("WrongPrim", classOf[WrongPrim].getName, 4, 4, -1, -1, Array(prim("x", 0, 4, "I")))
    val e      = intercept[TwinException](new ReflectiveTwin(layout, classOf[WrongPrim], Twins(java.util.HashMap())))
    assert(e.getMessage.contains("has type F but the layout expects I"), e.getMessage)
  }

  test("a layout that has drifted from the class fails on load") {
    def one(f: Field) = Layout("L", classOf[Inner].getName, 16, 8, -1, -1, Array(f))
    mismatch(one(prim("a", 0, 4, "I")), classOf[Inner], "has type F but the layout expects I")
    mismatch(one(prim("gone", 0, 4, "F")), classOf[Inner], "has no field `gone`")
    mismatch(one(prim("a", 0, 8, "F")), classOf[Inner], "is 8 bytes in the layout")
    mismatch(one(Field("a", "", Kind.ARRAY, 0, 8, "")), classOf[Inner], "is an array in the layout")
    mismatch(one(Field("a", "", Kind.STRUCT, 0, 8, "")), classOf[Inner], "is an object in the layout")
  }

  test("a private field the compiler renamed for a nested class resolves by its source name") {
    val x      = Expanded()
    val access = FieldAccess.of(classOf[Expanded], "a", "I")
    assertEquals(access.get(x), 7: Any)
    assertEquals(x.viaLocal, 7)
  }

  test("a renamed private field resolves in the class that declares it") {
    val x = TwiceMore()
    assertEquals(FieldAccess.of(classOf[TwiceMore], "a", "I").get(x), 2: Any)
    assertEquals(FieldAccess.of(classOf[Twice], "a", "I").get(x), 1: Any)
  }

  test("a private JDK field is refused without --add-opens and names the flag") {
    val e =
      intercept[TwinException](FieldAccess.of(classOf[java.util.ArrayList[?]], "elementData", "[Ljava/lang/Object;"))
    assert(e.getMessage.contains("--add-opens java.base/java.util=ALL-UNNAMED"), e.getMessage)
  }

  test("private JDK fields read and write back through VarHandles with --add-opens") {
    val (code, out) = ChildJvm.run(
      "polyregion.TwinVarHandleMain",
      Map.empty,
      List("--add-opens", "java.base/java.util=ALL-UNNAMED")
    )
    assertEquals(code, 0, out)
    assert(out.contains("twin varhandle ok"), out)
  }
}
