package polyregion.scalalang

import scala.quoted.*

object RangeRewrite {

  @SuppressWarnings(Array("bonsai:as-instance-of"))
  def apply(using q: Quotes)(term: q.reflect.Term): Option[q.reflect.Term] = {
    val decoder = RangeDecoder(q)
    decoder.rewrite(term.asExpr).map(_.asInstanceOf[q.reflect.Term])
  }

  private class RangeDecoder(val q: Quotes) extends ParChain {
    import q.reflect.*

    private val module = Ref(Symbol.requiredModule("polyregion.scalalang.RangeOps"))

    private val intWrapperSymbols = Set(
      "scala.LowPriorityImplicits.intWrapper",
      "scala.Predef.intWrapper"
    )

    private val nonIntWrappers = Set(
      "scala.runtime.RichLong",
      "scala.runtime.RichFloat",
      "scala.runtime.RichDouble",
      "scala.runtime.RichChar"
    )

    private def isRange(t: Term): Boolean =
      t.tpe.widen.dealias <:< TypeRepr.of[scala.collection.immutable.Range]

    private def isSeq(t: Term): Boolean =
      t.tpe.widen.dealias.typeSymbol.fullName == "scala.collection.immutable.IndexedSeq"

    private def isEvidence(t: Term): Boolean =
      t.tpe.widen.dealias.baseType(Symbol.requiredClass("scala.math.Numeric")) match {
        case _: AppliedType => true
        case _              => false
      }

    private def intWrapperStart(t: Term): Option[Term] =
      collectArgs(peel(t).term) match {
        case (r: Ref, _, List(List(start))) if intWrapperSymbols(r.symbol.fullName) => Some(start)
        case _                                                                      => None
      }

    def rewrite(expr: Expr[Any]): Option[Term] = {
      val peeled = peel(expr.asTerm)
      rewriteBase(peeled.term).map(peeled.wrap)
    }

    private def rewriteBase(term: Term): Option[Term] = {
      val (base, _, argss) = collectArgs(term)
      base match {
        case Select(qual, name) =>
          val args = argss.flatten.filterNot(isEvidence(_))

          if (name == "until" || name == "to") {
            intWrapperStart(qual)
              .flatMap { start =>
                val mapped = if (args.size == 2) name + "Step" else name
                Option.when(args.size == 1 || args.size == 2)(
                  Select.unique(module, mapped).appliedToArgs(start :: args)
                )
              }
              .orElse {
                if (nonIntWrappers(qual.tpe.widen.dealias.typeSymbol.fullName))
                  report.errorAndAbort("ranges are lowered only for Int bounds", qual.pos)
                else None
              }
          } else if (isRange(qual) || isSeq(qual)) {
            val rewrittenQual = rewrite(qual.asExpr).getOrElse(qual)
            val seq           = isSeq(qual)
            val mapped        = if (seq) "seq" + name.head.toUpper + name.tail else name
            val target        = Select.unique(module, mapped)
            Some {
              if (name == "foldLeft")
                args.headOption.fold(target.appliedToArgs(rewrittenQual :: args)) { z =>
                  target.appliedToTypes(List(z.tpe.widen.dealias)).appliedToArgs(rewrittenQual :: args)
                }
              else target.appliedToArgs(rewrittenQual :: args)
            }
          } else None
        case _ => None
      }
    }
  }
}
