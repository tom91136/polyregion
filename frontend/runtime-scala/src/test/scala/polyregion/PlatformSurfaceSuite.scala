package polyregion

import polyregion.scalalang.{blocking, callback, future}

class PlatformSurfaceSuite extends munit.FunSuite {

  private def members(o: AnyRef, tpe: Class[?]): Set[String] =
    o.getClass.getMethods
      .filter(m => m.getParameterCount == 0 && tpe.isAssignableFrom(m.getReturnType))
      .map(_.getName)
      .toSet

  private val callbackPlatforms = members(callback, classOf[scalalang.Platform])

  test("blocking exposes every callback platform") {
    assertEquals(members(blocking, classOf[scalalang.LiftedPlatform[?]]), callbackPlatforms)
  }

  test("future exposes every callback platform") {
    assertEquals(members(future, classOf[scalalang.LiftedPlatform[?]]), callbackPlatforms)
  }
}
