package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.pass.TypeOps.sameType

private object Overloads {

  private def receiverTypeArgs(ivk: p.Expr.Invoke): List[p.Type] = ivk.receiver.toList.flatMap(_.tpe match {
    case p.Type.Struct(_, args)                => args
    case p.Type.Ptr(p.Type.Struct(_, args), _) => args
    case _                                     => Nil
  })

  def appliedTypeArgs(ivk: p.Expr.Invoke, expected: Int): List[p.Type] = {
    val combined = receiverTypeArgs(ivk) ++ ivk.tpeArgs
    if (ivk.tpeArgs.size == expected) ivk.tpeArgs
    else if (combined.size == expected) combined
    else ivk.tpeArgs
  }

  def matching(ivk: p.Expr.Invoke, candidates: List[p.Function]): List[p.Function] = {
    def exact(expected: p.Type, actual: p.Term): Boolean = actual match {
      case p.Term.NullPtrConst(comp, _, _) =>
        expected match {
          case p.Type.Ptr(expectedComp, _) => sameType(expectedComp, comp)
          case _                           => false
        }
      case _ => sameType(expected, actual.tpe)
    }
    def erasedCallable(expected: p.Type, actual: p.Term): Boolean = expected match {
      case p.Type.Ptr(p.Type.Nothing, _) => actual.tpe.isFnRef
      case _                             => false
    }
    val argumentCount = ivk.args.size
    val receiverCount = ivk.receiver.size
    def matches(accepts: (p.Type, p.Term) => Boolean) = candidates.filter { f =>
      val varToTpeLut = f.tpeVars.map(_.name).zip(appliedTypeArgs(ivk, f.tpeVars.size)).toMap
      val sig =
        if (varToTpeLut.isEmpty) f.signature
        else Binders.instantiateIn(f.signature, varToTpeLut)
      val flatSigParams = sig.callParams
      flatSigParams.size == argumentCount &&
      sig.receiver.size == receiverCount &&
      sig.receiver.zip(ivk.receiver).forall(exact(_, _)) &&
      flatSigParams.zip(ivk.args).forall(accepts(_, _)) &&
      sameType(sig.rtn, ivk.rtn)
    }
    matches(exact(_, _)) match {
      case Nil   => matches((expected, actual) => exact(expected, actual) || erasedCallable(expected, actual))
      case found => found
    }
  }
}
