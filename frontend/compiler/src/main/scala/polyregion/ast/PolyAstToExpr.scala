package polyregion.ast

import polyregion.ast.PolyAST as p

import scala.reflect.ClassTag

@SuppressWarnings(Array("scalafix:GivenPlacement.orphan-given"))
object PolyAstToExpr {

  import scala.quoted.*

  given ToExpr[p.Sym] with {
    def apply(x: p.Sym)(using Quotes): Expr[p.Sym] = '{ p.Sym(${ Expr(x.fqn) }) }
  }
  given ToExpr[p.Named] with {
    def apply(x: p.Named)(using Quotes): Expr[p.Named] = '{ p.Named(${ Expr(x.symbol) }, ${ Expr(x.tpe) }) }
  }
  given ToExpr[p.Type.Struct] with {
    def apply(x: p.Type.Struct)(using Quotes): Expr[p.Type.Struct] = '{
      p.Type.Struct(${ Expr(x.name) }, ${ Expr(x.args) })
    }
  }
  given ToExpr[p.Type.Var] with {
    def apply(x: p.Type.Var)(using Quotes): Expr[p.Type.Var] = '{
      p.Type.Var(${ Expr(x.name) }, ${ Expr(x.exactSizeInBytes) })
    }
  }

  given ToExpr[p.StructDef] with {
    def apply(x: p.StructDef)(using Quotes): Expr[p.StructDef] = '{
      p.StructDef(
        ${ Expr(x.name) },
        ${ Expr(x.tpeVars) },
        ${ Expr(x.members) },
        ${ Expr(x.parents) }
      )
    }
  }

  given ToExpr[p.Type.Space] with {
    def apply(x: p.Type.Space)(using Quotes): Expr[p.Type.Space] = x match {
      case p.Type.Space.Local    => '{ p.Type.Space.Local }
      case p.Type.Space.Global   => '{ p.Type.Space.Global }
      case p.Type.Space.Private  => '{ p.Type.Space.Private }
      case p.Type.Space.Constant => '{ p.Type.Space.Constant }
    }
  }

  given ToExpr[p.Type] with {
    def apply(x: p.Type)(using Quotes): Expr[p.Type] = x match {
      case p.Type.Var(name, exactSizeInBytes) => '{ p.Type.Var(${ Expr(name) }, ${ Expr(exactSizeInBytes) }) }
      case p.Type.Float16                     => '{ p.Type.Float16 }
      case p.Type.Float32                     => '{ p.Type.Float32 }
      case p.Type.Float64                     => '{ p.Type.Float64 }
      case p.Type.Bool1                       => '{ p.Type.Bool1 }
      case p.Type.IntU8                       => '{ p.Type.IntU8 }
      case p.Type.IntU16                      => '{ p.Type.IntU16 }
      case p.Type.IntU32                      => '{ p.Type.IntU32 }
      case p.Type.IntU64                      => '{ p.Type.IntU64 }
      case p.Type.IntS8                       => '{ p.Type.IntS8 }
      case p.Type.IntS16                      => '{ p.Type.IntS16 }
      case p.Type.IntS32                      => '{ p.Type.IntS32 }
      case p.Type.IntS64                      => '{ p.Type.IntS64 }
      case p.Type.Unit0                       => '{ p.Type.Unit0 }

      case p.Type.Struct(name, args) =>
        '{ p.Type.Struct(${ Expr(name) }, ${ Expr(args) }) }
      case p.Type.Ptr(component, space) =>
        '{ p.Type.Ptr(${ Expr(component) }, ${ Expr(space) }) }
      case p.Type.Arr(component, length, space) =>
        '{ p.Type.Arr(${ Expr(component) }, ${ Expr(length) }, ${ Expr(space) }) }
      case p.Type.FnRef(name) => '{ p.Type.FnRef(${ Expr(name) }) }
      case p.Type.Exec(tpeVars, args, rtn) =>
        '{ p.Type.Exec(${ Expr(tpeVars) }, ${ Expr(args) }, ${ Expr(rtn) }) }
      case p.Type.Nothing => '{ p.Type.Nothing }
    }
  }

}
