package polyregion.javalang

import polyregion.ast.PolyAST as p

class StreamHelperRefusalSuite extends munit.FunSuite {

  test("a stage helper that lost its lowered function is refused") {
    @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
    val blank   = LaunchCore.Callable(null, Nil, None, Nil, 'I', Nil, Nil)
    val failure = StreamProgram.stageHelper(blank, p.Sym("polyregion.javalang.Ops.missing"))
    assert(failure.isLeft, "a missing helper function must be refused")
    assert(
      failure.left.toOption.get.getMessage.contains("was not lowered as a stage helper"),
      failure.left.toOption.get.getMessage
    )
  }
}
