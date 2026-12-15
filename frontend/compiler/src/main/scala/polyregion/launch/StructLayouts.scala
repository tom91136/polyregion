package polyregion.launch

import cats.syntax.all.*
import polyregion.ast.{CodeGen, MsgPack, PolyAST as p, *}
import polyregion.jvm.compiler as ct

object StructLayouts {

  def withCompiler[A](f: ct.Compiler => A): A = {
    val compiler = ct.Compiler.create()
    try f(compiler)
    finally compiler.close()
  }

  private def agreed(definition: p.StructDef, layouts: List[(String, ct.StructLayout)]): Result[ct.StructLayout] = {
    val shape = (layout: ct.StructLayout) =>
      (layout.sizeInBytes, layout.alignment, layout.members.map(m => (m.name, m.offsetInBytes, m.sizeInBytes)).toList)
    if (layouts.map(entry => shape(entry._2)).distinct.size == 1) layouts.head._2.success
    else s"the layout of `${definition.name.repr}` differs between the targets ${layouts.map(_._1).mkString(", ")}".fail
  }

  def of(
      definition: p.StructDef,
      others: List[p.StructDef],
      options: CompileOptions
  ): Result[ct.StructLayout] =
    withCompiler { compiler =>
      for {
        encoded <- Either.catchNonFatal(MsgPack.encode(CodeGen.structDefsVersioned(others :+ definition)))
        layouts <- (CompileOptions.Default.targets ::: options.targets).distinct.traverse { target =>
          Either.catchNonFatal(
            s"${target.name}@${target.arch}" ->
              compiler
                .layoutOf(encoded, ct.Options.of(compiler.targetByName(target.name), target.arch))
                .find(_.name == definition.name.repr)
                .get
          )
        }
        layout <- agreed(definition, layouts)
      } yield layout
    }
}
