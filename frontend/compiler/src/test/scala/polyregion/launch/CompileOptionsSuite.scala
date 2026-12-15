package polyregion.launch

import polyregion.jvm.compiler.Opt

class CompileOptionsSuite extends munit.FunSuite {

  test("settings default to a host-only ahead-of-time build") {
    assertEquals(CompileOptions.fromSettings(Nil), Right(CompileOptions.Default))
  }

  test("repeated settings accumulate targets and capabilities") {
    val options = CompileOptions
      .fromSettings(
        List(
          "polyregion.targets=host@native",
          "polyregion.targets=cuda@sm_80",
          "polyregion.opt=O3",
          "polyregion.jit=true",
          "polyregion.library.path=/a:/b",
          "polyregion.library.capabilities=spectra.dpl@host",
          "polyregion.library.capabilities=spectra.thrust@cuda",
          "unrelated=value"
        )
      )
      .fold(error => fail(error), identity)
    assertEquals(
      options.targets,
      List(CompileOptions.DeviceTarget("host", "native"), CompileOptions.DeviceTarget("cuda", "sm_80"))
    )
    assertEquals(options.targetList, "host@native,cuda@sm_80")
    assertEquals(options.targetNames, List("host", "cuda"))
    assertEquals(options.opt, Opt.O3)
    assert(options.jit)
    assertEquals(options.roots, "/a:/b")
    assertEquals(options.capabilityList, "spectra.dpl@host,spectra.thrust@cuda")
  }

  test("a target without an architecture is native") {
    assertEquals(CompileOptions.parseTarget("host"), CompileOptions.DeviceTarget("host", "native"))
  }

  test("reject an unknown optimisation level and a malformed jit flag") {
    assert(CompileOptions.fromSettings(List("polyregion.opt=O9")).isLeft)
    assert(CompileOptions.fromSettings(List("polyregion.jit=maybe")).isLeft)
  }
}
