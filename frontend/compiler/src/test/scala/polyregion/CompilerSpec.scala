package polyregion

class CompilerSpec extends munit.FunSuite {

  test("empty") {
    CompilerTests.compilerAssert {}
  }

  test("unit") {
    CompilerTests.compilerAssert(())
  }

  test("constant") {
    CompilerTests.compilerAssert(1)
  }

  test("simple") {
    CompilerTests.compilerAssert {
      val a = 1
      val b = 2
      a + b
    }
  }

  test("local function single") {
    CompilerTests.compilerAssert {
      val c                  = 12
      def f1(a: Int, b: Int) = a + b + c
      f1(1, 2)
    }
  }

  test("local function repeated") {
    CompilerTests.compilerAssert {
      val c = 12
      @SuppressWarnings(Array("bonsai:constant-argument"))
      def f1(a: Int, b: Int) = a + b + c
      f1(1, 2) + f1(1, 2)
    }
  }

  test("local function multiple") {
    CompilerTests.compilerAssert {
      val c                  = 12
      def f1(a: Int, b: Int) = a + b + c
      def f2()               = f1(2, 1)
      f1(1, 2) + f2() + f2()
    }
  }

  test("nested local function") {
    CompilerTests.compilerAssert {
      val c = 12
      def f2(a: Int, b: Int) = {
        def f1(a: Int, b: Int) = a + b + c
        a + b + f1(a, b)
      }
      f2(1, 2)
    }
  }

  test("external function") {
    def fn0 = 12
    class Foo {
      val m         = 2
      def a()       = m + m
      def b(x: Int) = m + x
    }

    CompilerTests.compilerAssert {
      val f = Foo()
      f.m + f.a() + f.b(f.m) + fn0
    }
  }

  class Base(val a: Int) {
    def foo(n: Int): Int = a + n
  }

  class ClassA(a: Int) extends Base(a) {
    override def foo(n: Int): Int = 42 + n + super.foo(n)
  }

  class ClassB(val b: Int) extends Base(42) {
    override def foo(n: Int): Int = b
  }

  test("dynamic dispatch") {
    CompilerTests.compilerAssert {
      val o: Base = if (true) ClassA(2) else ClassB(9)
      o.foo(2)
    }
  }

  test("static dispatch") {
    CompilerTests.compilerAssert {
      val m = ClassB(123)
      m.foo(12345)
    }
  }

  test("local lambda") {
    CompilerTests.compilerAssert {
      val twice: Int => Int = (a: Int) => a + a
      twice(1)
    }
  }

}
