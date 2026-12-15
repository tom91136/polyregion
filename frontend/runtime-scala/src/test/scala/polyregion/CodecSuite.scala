package polyregion

import polyregion.jvm.compiler as ct
import polyregion.jvm.runtime as rt
import polyregion.jvm.marshal.{
  Codecs,
  FieldAccess,
  GeneratedCodec,
  Marshal,
  MarshalException,
  ReflectiveCodec,
  TypeLayout
}
import polyregion.jvm.marshal.TypeLayout.{Field, Kind}

import java.nio.{ByteBuffer, ByteOrder}
import scala.jdk.CollectionConverters.*

@SuppressWarnings(Array("scalafix:DisableSyntax.var", "scalafix:MutableExposure.exposed-mutable"))
object CodecSuite {
  class Expanded {
    private val a = 7
    def viaLocal: Int = {
      class Reader { def get: Int = a }
      Reader().get
    }
  }
  @SuppressWarnings(Array("bonsai:base-class-single-subclass"))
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
  class BeaconCodec(layout: TypeLayout, codecs: Codecs) extends GeneratedCodec(layout, codecs) {
    @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
    def write(m: Marshal, root: AnyRef, dst: ByteBuffer, at: Int): Unit = {
      val b = root match { case beacon: Beacon => beacon }
      dst.putInt(at + offsets(0), b.code)
      dst.put(at + offsets(1), if (b.lit) 1.toByte else 0.toByte)
      putTag(root, dst, at)
    }
    @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
    def read(m: Marshal, root: AnyRef, src: ByteBuffer, at: Int): Unit = {
      val b = root match { case beacon: Beacon => beacon }
      b.code = src.getInt(at + offsets(0))
      b.lit = GeneratedCodec.getBool(src, at + offsets(1))
    }
  }

  class Good(var x: Int, var y: Int)
  class Bad(var z: Long, var w: Long)
  class DriftHolder(var inner: Object)
  class WrongPrim(var x: Float)

  def prim(name: String, offset: Int, size: Int, descriptor: String): Field =
    Field(name, descriptor = descriptor, kind = Kind.PRIM, offset = offset, size = size, element = "")

  val primsLayout: TypeLayout = TypeLayout(
    "Prims",
    className = classOf[Prims].getName,
    size = 48,
    alignment = 8,
    tagOffset = -1,
    tag = -1,
    fields = Array(
      prim("b", offset = 0, size = 1, descriptor = "B"),
      prim("s", offset = 2, size = 2, descriptor = "S"),
      prim("c", offset = 4, size = 2, descriptor = "C"),
      prim("i", offset = 8, size = 4, descriptor = "I"),
      prim("j", offset = 16, size = 8, descriptor = "J"),
      prim("f", offset = 24, size = 4, descriptor = "F"),
      prim("d", offset = 32, size = 8, descriptor = "D"),
      prim("z", offset = 40, size = 1, descriptor = "Z")
    )
  )
  val innerLayout: TypeLayout = TypeLayout(
    "Inner",
    className = classOf[Inner].getName,
    size = 16,
    alignment = 8,
    tagOffset = -1,
    tag = -1,
    fields = Array(prim("a", offset = 0, size = 4, descriptor = "F"), prim("b", offset = 8, size = 8, descriptor = "D"))
  )
  val outerLayout: TypeLayout = TypeLayout(
    "Outer",
    className = classOf[Outer].getName,
    size = 32,
    alignment = 8,
    tagOffset = -1,
    tag = -1,
    fields = Array(
      prim("id", offset = 0, size = 4, descriptor = "I"),
      Field("inner", descriptor = "", kind = Kind.STRUCT, offset = 8, size = 16, element = "Inner"),
      prim("tail", offset = 24, size = 8, descriptor = "J")
    )
  )
  val holderLayout: TypeLayout = TypeLayout(
    "Holder",
    className = classOf[Holder].getName,
    size = 24,
    alignment = 8,
    tagOffset = -1,
    tag = -1,
    fields = Array(
      Field("items", descriptor = "", kind = Kind.ARRAY, offset = 0, size = 8, element = "Inner"),
      Field("ints", descriptor = "", kind = Kind.ARRAY, offset = 8, size = 8, element = ""),
      Field("more", descriptor = "", kind = Kind.ARRAY, offset = 16, size = 8, element = "")
    )
  )
  val gridLayout: TypeLayout =
    TypeLayout(
      "Grid",
      className = classOf[Grid].getName,
      size = 8,
      alignment = 8,
      tagOffset = -1,
      tag = -1,
      fields = Array(Field("rows", descriptor = "", kind = Kind.ARRAY, offset = 0, size = 8, element = ""))
    )
  val taggedLayout: TypeLayout = TypeLayout(
    "Tagged",
    className = classOf[Tagged].getName,
    size = 8,
    alignment = 4,
    tagOffset = 4,
    tag = 7,
    fields = Array(prim("x", offset = 0, size = 4, descriptor = "I"))
  )

  def layout(name: String, cls: Class[?], size: Int, fields: Field*): TypeLayout =
    TypeLayout(
      name,
      className = cls.getName,
      size = size,
      alignment = 8,
      tagOffset = -1,
      tag = -1,
      fields = fields.toArray
    )

  def ref(name: String, element: String, kind: Kind = Kind.ARRAY): Field =
    Field(name, descriptor = "", kind = kind, offset = 0, size = 8, element = element)

  val nodeLayout: TypeLayout = layout("Node", classOf[Node], 8, ref("children", "Node"))
  val linkLayout: TypeLayout = layout("Link", classOf[Link], 8, ref("next", "Link", Kind.STRUCT))
  val pair2Layout: TypeLayout = layout(
    "Pair2",
    classOf[Pair2],
    32,
    Field("a", descriptor = "", kind = Kind.STRUCT, offset = 0, size = 16, element = "Inner"),
    Field("b", descriptor = "", kind = Kind.STRUCT, offset = 16, size = 16, element = "Inner")
  )
  val fixedLayout: TypeLayout = layout("Fixed", classOf[Fixed], 4, prim("x", offset = 0, size = 4, descriptor = "I"))
  val wrongLayout: TypeLayout = layout("Wrong", classOf[Wrong], 8, ref("items", "Inner"))
  val wideLayout: TypeLayout = layout(
    "Wide",
    classOf[Wide],
    8,
    Field("xs", descriptor = "[I", kind = Kind.ARRAY, offset = 0, size = 8, element = "")
  )
  val beaconLayout: TypeLayout =
    TypeLayout(
      "Beacon",
      className = classOf[Beacon].getName,
      size = 12,
      alignment = 4,
      tagOffset = 8,
      tag = 42,
      fields =
        Array(prim("code", offset = 0, size = 4, descriptor = "I"), prim("lit", offset = 4, size = 1, descriptor = "Z"))
    )

  val goodLayout: TypeLayout = layout(
    "Good",
    classOf[Good],
    8,
    prim("x", offset = 0, size = 4, descriptor = "I"),
    prim("y", offset = 4, size = 4, descriptor = "I")
  )
  val badLayout: TypeLayout = layout(
    "Bad",
    classOf[Bad],
    16,
    prim("z", offset = 0, size = 8, descriptor = "J"),
    prim("w", offset = 8, size = 8, descriptor = "J")
  )
  val driftHolderLayout: TypeLayout = layout(
    "DriftHolder",
    classOf[DriftHolder],
    8,
    Field("inner", descriptor = "", kind = Kind.STRUCT, offset = 0, size = 8, element = "Good")
  )

  val cellInnerLayout: TypeLayout =
    TypeLayout(
      "CellInner",
      className = classOf[Inner].getName,
      size = 16,
      alignment = 8,
      tagOffset = -1,
      tag = -1,
      fields =
        Array(prim("a", offset = 0, size = 4, descriptor = "F"), prim("b", offset = 8, size = 8, descriptor = "D")),
      needsCells = true
    )
  val cellNodeLayout: TypeLayout =
    TypeLayout(
      "CellNode",
      className = classOf[Node].getName,
      size = 8,
      alignment = 8,
      tagOffset = -1,
      tag = -1,
      fields = Array(ref("children", "CellNode")),
      needsCells = true
    )
  val immutableGoodLayout: TypeLayout =
    TypeLayout(
      "Good",
      className = classOf[Good].getName,
      size = 8,
      alignment = 8,
      tagOffset = -1,
      tag = -1,
      fields = Array(
        Field("x", descriptor = "I", kind = Kind.PRIM, offset = 0, size = 4, element = "", readOnly = true),
        Field("y", descriptor = "I", kind = Kind.PRIM, offset = 4, size = 4, element = "", readOnly = true)
      )
    )

  val all: List[TypeLayout] = List(primsLayout, innerLayout, outerLayout, holderLayout, gridLayout, taggedLayout)
}

@SuppressWarnings(Array("bonsai:pure-discard", "scalafix:DisableSyntax.null"))
class CodecSuite extends munit.FunSuite {
  import CodecSuite.*

  private val rows = DeviceRow.all

  private def codecs(layouts: List[TypeLayout] = all) = Codecs(
    java.util.HashMap(layouts.map(l => l.className -> l).toMap.asJava)
  )

  private class Fixture(val ctx: rt.Context) {
    val residency: rt.Residency = ctx.residency()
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

  private def withRow(row: DeviceRow)(f: Fixture => Unit): Unit = row.device match {
    case None => assume(cond = false, s"no ${row.label} device in the catalogue")
    case Some(device) =>
      val ctx = rt.Context.create(device)
      try f(Fixture(ctx))
      finally ctx.close()
  }

  test("layouts round trip through their text encoding") {
    val decoded = TypeLayout.decodeAll(TypeLayout.encodeAll(all.asJava))
    assertEquals(decoded.size, all.size)
    all.foreach { l =>
      val d = decoded.get(l.name)
      assertEquals(d.encode, l.encode)
      assertEquals(d.fields.map(_.toString).toList, l.fields.map(_.toString).toList)
    }
    val awkward = TypeLayout(
      "a:b,c~d|e@f;g",
      className = "x.Y",
      size = 4,
      alignment = 4,
      tagOffset = -1,
      tag = -1,
      fields = Array(Field("n@m:o", descriptor = "[Lx/Y;", kind = Kind.ARRAY, offset = 0, size = 8, element = "x:y"))
    )
    assertEquals(TypeLayout.decode(awkward.encode).encode, awkward.encode)
    assertEquals(TypeLayout.decode(awkward.encode).fields.head.name, "n@m:o")
  }

  test("an unknown layout encoding is rejected") {
    intercept[MarshalException](TypeLayout.decodeAll("TL9~x"))
  }

  rows.foreach { row =>
    test(s"[${row.label}] primitives round trip") {
      withRow(row) { fx =>
        val p = Prims(1, 2, 'c', 4, 5L, 6f, 7.0, z = true)
        val m = Marshal(fx.residency, codecs())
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
        val m     = Marshal(fx.residency, codecs())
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
        val m     = Marshal(fx.residency, codecs())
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
        val m      = Marshal(fx.residency, codecs())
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
        val m = Marshal(fx.residency, codecs())
        try {
          val img = fx.device(m.instance(Tagged(5)), 8)
          assertEquals((img.getInt(0), img.getInt(4)), (5, 7))
        } finally m.close()
      }
    }

    test(s"[${row.label}] a hand-written generated codec writes, tags and reads back") {
      withRow(row) { fx =>
        val registry = codecs(List(beaconLayout))
        registry.add(BeaconCodec(beaconLayout, registry))
        val b = Beacon(9, lit = true)
        val m = Marshal(fx.residency, registry)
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
        val before = fx.residency.stats().releases
        val m      = Marshal(fx.residency, codecs())
        try m.instance(Holder(Array(Inner(1f, 2.0)), Array(1), Array(2)))
        finally m.close()
        assertEquals(m.stagedBuffers, 0)
        assertEquals(fx.residency.stats().releases - before, if (fx.ctx.sharedAddressSpace) 0L else 4L)
      }
    }

    test(s"[${row.label}] a null nested object and a mixed array are rejected") {
      withRow(row) { fx =>
        val m = Marshal(fx.residency, codecs())
        try {
          val e = intercept[MarshalException](m.instance(Outer(1, null, 2L)))
          assert(e.getMessage.contains("is null"), e.getMessage)
          val h =
            intercept[MarshalException](
              m.array(Array[AnyRef](Inner(1f, 1.0), Prims(1, 1, 'a', 1, 1L, 1f, 1.0, z = true)))
            )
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
        val m = Marshal(fx.residency, codecs())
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
        val m = Marshal(fx.residency, codecs(List(nodeLayout)))
        try {
          val e = intercept[MarshalException](m.instance(n))
          assert(e.getMessage.contains("children"), e.getMessage)
          assert(e.getMessage.contains("Cyclic"), e.getMessage)
        } finally m.close()
      }
    }

    test(s"[${row.label}] a cyclic graph through an inline object is rejected naming the field") {
      withRow(row) { fx =>
        val l = Link(null)
        l.next = l
        val m = Marshal(fx.residency, codecs(List(linkLayout)))
        try {
          val e = intercept[MarshalException](m.instance(l))
          assert(e.getMessage.contains("next"), e.getMessage)
          assert(e.getMessage.contains("Cyclic"), e.getMessage)
        } finally m.close()
      }
    }

    test(s"[${row.label}] cell staging keeps one host instance for the same object in two slots") {
      withRow(row) { fx =>
        val shared = Inner(1f, 2.0)
        val cells  = Array(shared, shared)
        val m      = Marshal(fx.residency, codecs(List(cellInnerLayout)))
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
        val m = Marshal(fx.residency, codecs(List(cellNodeLayout)))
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
        val m     = Marshal(fx.residency, codecs(List(cellInnerLayout)))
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
        val m     = Marshal(fx.residency, codecs(List(cellInnerLayout)))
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
        val m = Marshal(fx.residency, codecs(List(cellInnerLayout)))
        try {
          val e = intercept[MarshalException](m.array(Array[AnyRef](Inner(1f, 2.0))))
          assert(e.getMessage.contains("exactly its element type"), e.getMessage)
        } finally m.close()
      }
    }

    test(s"[${row.label}] an immutable element stays packed at its declared layout") {
      withRow(row) { fx =>
        val good  = Good(11, 22)
        val items = Array[AnyRef](good)
        val m     = Marshal(fx.residency, codecs(List(immutableGoodLayout)))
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
        val m      = Marshal(fx.residency, codecs(List(pair2Layout, innerLayout)))
        try {
          val e = intercept[MarshalException](m.instance(Pair2(shared, shared)))
          assert(e.getMessage.contains("more than once"), e.getMessage)
        } finally m.close()
      }
    }

    test(s"[${row.label}] settle reads into the child captured at write time") {
      withRow(row) { fx =>
        val captured = Inner(1f, 2.0)
        val o        = Outer(1, captured, 3L)
        val m        = Marshal(fx.residency, codecs())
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
        val m = Marshal(fx.residency, codecs())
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
        val m        = Marshal(fx.residency, codecs())
        val latch    = java.util.concurrent.CountDownLatch(1)
        val failure  = java.util.concurrent.atomic.AtomicReference[Throwable]()
        val uploaded = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder)
        try {
          fx.residency.upload(
            uploaded,
            _ => {
              try m.array(Array(1))
              catch { case t: Throwable => failure.set(t) }
              latch.countDown()
            }
          )
          assert(latch.await(10, java.util.concurrent.TimeUnit.SECONDS), "the completion thread deadlocked in Marshal")
          failure.get match {
            case _: IllegalStateException => ()
            case other                    => fail(String.valueOf(other))
          }
        } finally {
          fx.residency.release(uploaded)
          m.close()
        }
      }
    }

    test(s"[${row.label}] an array field whose host element has another layout is rejected") {
      withRow(row) { _ =>
        val e = intercept[MarshalException](codecs(List(wrongLayout, innerLayout, primsLayout)).of(classOf[Wrong]))
        assert(e.getMessage.contains("Inner"), e.getMessage)
      }
    }
  }

  test("a final field the layout reads back is rejected, a read-only one is left alone") {
    val e = intercept[MarshalException](codecs(List(fixedLayout)).of(classOf[Fixed]))
    assert(e.getMessage.contains("final"), e.getMessage)
    val readOnly = TypeLayout(
      "Fixed",
      className = classOf[Fixed].getName,
      size = 4,
      alignment = 4,
      tagOffset = -1,
      tag = -1,
      fields =
        Array(Field("x", descriptor = "I", kind = Kind.PRIM, offset = 0, size = 4, element = "", readOnly = true))
    )
    assertEquals(codecs(List(readOnly)).of(classOf[Fixed]).layout.fields.head.readOnly, true)
    assertEquals(TypeLayout.decode(readOnly.encode).fields.head.readOnly, true)
    assertEquals(TypeLayout.decode(primsLayout.encode).fields.head.readOnly, false)
  }

  test("a primitive array field with a different host element type is rejected") {
    val e = intercept[MarshalException](codecs(List(wideLayout)).of(classOf[Wide]))
    assert(e.getMessage.contains("[J"), e.getMessage)
  }

  test("struct layouts derive array descriptors and element names") {
    val sdef = polyregion.ast.PolyAST.StructDef(
      polyregion.ast.PolyAST.Sym("Sample"),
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
    val derived = polyregion.launch.TypeLayouts.of(sdef, laid.head)
    assertEquals(derived.fields.map(_.descriptor).toList, List("[I", "[D"))
  }

  test("duplicate layout names are rejected") {
    val e =
      intercept[MarshalException](
        TypeLayout.decodeAll(TypeLayout.encodeAll(java.util.Arrays.asList(innerLayout, innerLayout)))
      )
    assert(e.getMessage.contains("Duplicate"), e.getMessage)
  }

  test("corrupt layout text fails with a marshal exception") {
    List("TL3~a:b:4:4:-1:-1::x@0:4:p:I:%0", "TL3~a:b:4:4:-1:-1::x:4:p:I:", "TL3~a:b:4:4:-1:-1::x@0:4::I:").foreach {
      text =>
        intercept[MarshalException](TypeLayout.decodeAll(text))
    }
  }

  test("a class without a layout is rejected with the known names") {
    val e = intercept[MarshalException](codecs(List(innerLayout)).of(classOf[Prims]))
    assert(e.getMessage.contains("No device layout for " + classOf[Prims].getName), e.getMessage)
  }

  private def mismatch(layout: TypeLayout, cls: Class[?], expect: String): Unit = {
    val e = intercept[MarshalException](ReflectiveCodec(layout, cls, Codecs(java.util.HashMap())))
    assert(e.getMessage.contains(expect), e.getMessage)
  }

  test("a struct field holding a different layout is refused in strict mode") {
    withRow(rows.head) { fx =>
      val layouts = List(goodLayout, badLayout, driftHolderLayout)
      val codecs  = Codecs.decode(TypeLayout.encodeAll(layouts.asJava))
      val holder  = DriftHolder(Bad(1L, 2L))
      val m       = Marshal.inPlace(fx.ctx, codecs, null)
      try {
        val dst = ByteBuffer.allocate(8).order(ByteOrder.nativeOrder)
        java.util.Arrays.fill(dst.array(), 0x7f.toByte)
        val failure = intercept[MarshalException](codecs.of(classOf[DriftHolder]).write(m, holder, dst, 0))
        assert(failure.getMessage.contains("declares Good but holds a"), failure.getMessage)
        assert(dst.array().forall(_ == 0x7f.toByte), "the drifted field was written")
        m.child(holder, "inner", Bad(3L, 4L))
        val readFailure = intercept[MarshalException](codecs.of(classOf[DriftHolder]).read(m, holder, dst, 0))
        assert(readFailure.getMessage.contains("declares Good but holds a"), readFailure.getMessage)
      } finally m.close()
    }
  }

  test("a generated codec stamps the dispatch tag of the runtime class") {
    val tw = codecs(List(beaconLayout))
    tw.addTag(classOf[Beacon].getName, 99)
    val dst = ByteBuffer.allocate(12).order(ByteOrder.nativeOrder)
    BeaconCodec(beaconLayout, tw).write(null, Beacon(1, lit = true), dst, 0)
    assertEquals(dst.getInt(8), 99)
  }

  test("a same-size type drift is refused") {
    val layout = TypeLayout(
      "WrongPrim",
      className = classOf[WrongPrim].getName,
      size = 4,
      alignment = 4,
      tagOffset = -1,
      tag = -1,
      fields = Array(prim("x", offset = 0, size = 4, descriptor = "I"))
    )
    val e = intercept[MarshalException](ReflectiveCodec(layout, classOf[WrongPrim], Codecs(java.util.HashMap())))
    assert(e.getMessage.contains("has type F but the layout expects I"), e.getMessage)
  }

  test("a layout that has drifted from the class fails on load") {
    def one(f: Field) = TypeLayout(
      "L",
      className = classOf[Inner].getName,
      size = 16,
      alignment = 8,
      tagOffset = -1,
      tag = -1,
      fields = Array(f)
    )
    mismatch(
      one(prim("a", offset = 0, size = 4, descriptor = "I")),
      classOf[Inner],
      "has type F but the layout expects I"
    )
    mismatch(one(prim("gone", offset = 0, size = 4, descriptor = "F")), classOf[Inner], "has no field `gone`")
    mismatch(one(prim("a", offset = 0, size = 8, descriptor = "F")), classOf[Inner], "is 8 bytes in the layout")
    mismatch(
      one(Field("a", descriptor = "", kind = Kind.ARRAY, offset = 0, size = 8, element = "")),
      classOf[Inner],
      "is an array in the layout"
    )
    mismatch(
      one(Field("a", descriptor = "", kind = Kind.STRUCT, offset = 0, size = 8, element = "")),
      classOf[Inner],
      "is an object in the layout"
    )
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
      intercept[MarshalException](FieldAccess.of(classOf[java.util.ArrayList[?]], "elementData", "[Ljava/lang/Object;"))
    assert(e.getMessage.contains("--add-opens java.base/java.util=ALL-UNNAMED"), e.getMessage)
  }

  test("private JDK fields read and write back through VarHandles with --add-opens") {
    val (code, out) = ChildJvm.run(
      "polyregion.CodecVarHandleMain",
      Map.empty,
      List("--add-opens", "java.base/java.util=ALL-UNNAMED")
    )
    assertEquals(code, 0, out)
    assert(out.contains("codec varhandle ok"), out)
  }
}
