package polyregion.javalang

import cats.syntax.all.*
import com.sun.tools.javac.code.Symbol as JSymbol
import polyregion.ast.pass.Devirtualise.DispatchTarget
import polyregion.ast.{PolyAST as p, *}
import polyregion.bytecode.{ClassLayouts, MethodRef}

import javax.lang.model.element.{ElementKind, Modifier, TypeElement}
import scala.collection.immutable.{ListSet, VectorMap}
import scala.jdk.CollectionConverters.*

private object TreeDispatch {

  import TreeCalls.*
  import TreeObjects.*
  import TreeScope.*
  import TreeSymbols.*
  import TreeTerms.*

  private def candidateClasses(
      inputs: Inputs,
      witnessed: Iterable[TypeElement],
      owner: TypeElement
  ): List[TypeElement] = {
    val ownerTpe = inputs.types.erasure(owner.asType)
    (inputs.classTable.values.toList ++ witnessed)
      .filter(c =>
        !c.getModifiers.contains(Modifier.ABSTRACT) &&
          (c.getKind == ElementKind.CLASS || c.getKind == ElementKind.ENUM || c.getKind == ElementKind.RECORD) &&
          inputs.types.isSubtype(inputs.types.erasure(c.asType), ownerTpe)
      )
      .distinctBy(JavaTyper.structName(_))
      .sortBy(JavaTyper.structName(_))
  }

  private def declaredImplementation(
      inputs: Inputs,
      c: TypeElement,
      sym: JSymbol.MethodSymbol
  ): Option[JSymbol.MethodSymbol] =
    c.getEnclosedElements.asScala.collectFirst {
      case m: JSymbol.MethodSymbol
          if !m.getModifiers.contains(Modifier.ABSTRACT) && (m == sym || inputs.elements.overrides(m, sym, c)) =>
        m
    }

  // a concrete method not redeclared by a class runs as declared in the owner, which is viewed through
  private def implementationIn(
      inputs: Inputs,
      c: TypeElement,
      sym: JSymbol.MethodSymbol
  ): Option[JSymbol.MethodSymbol] =
    declaredImplementation(inputs, c, sym).orElse {
      Option
        .when(!sym.getModifiers.contains(Modifier.ABSTRACT))(
          LazyList
            .unfold(superclassOf(inputs, c).toOption.flatten)(_.map(t => t -> superclassOf(inputs, t).toOption.flatten))
            .flatMap(t => declaredImplementation(inputs, t, sym).map(t -> _))
            .headOption
        )
        .flatten
        .collect { case (t, m) if t == sym.owner => m }
    }

  def isOverridden(scope: Scope, sym: JSymbol.MethodSymbol): Boolean = sym.owner match {
    case owner: JSymbol.ClassSymbol =>
      candidateClasses(scope.inputs, scope.known.witnessed, owner).exists(c =>
        c != owner && declaredImplementation(scope.inputs, c, sym).exists(_ != sym)
      )
    case _ => false
  }

  // the candidate set is a lower bound: a class outside this compilation can implement the method, hence the host-written tag
  private def implementationsOf(
      inputs: Inputs,
      witnessed: Iterable[TypeElement],
      sym: JSymbol.MethodSymbol,
      within: Option[JSymbol.ClassSymbol] = None
  ): Result[List[(TypeElement, JSymbol.MethodSymbol)]] = sym.owner match {
    case declaring: JSymbol.ClassSymbol =>
      candidateClasses(inputs, witnessed, within.getOrElse(declaring)).traverse { c =>
        for {
          above <- stateAbove(inputs, c)
          _ <- above.fold(().success)(s =>
            (s"`${c.getQualifiedName}` is a candidate receiver of `${fullName(sym)}` but its superclass " +
              s"`${s.getQualifiedName}` carries instance state (${stateNames(s)}), which its layout has no room for").fail
          )
          impl <- implementationIn(inputs, c, sym)
            .map(c -> _)
            .failIfEmpty(
              s"`${c.getQualifiedName}` is a candidate receiver of `${fullName(sym)}` but inherits its " +
                "implementation rather than declaring one, which this lowering cannot dispatch to"
            )
        } yield impl
      }
    case _ => s"Cannot resolve implementations of `${fullName(sym)}`: it is not owned by a class".fail
  }

  def emitDispatch(
      scope: Scope,
      d: Dispatch,
      argLengths: List[Option[p.Term]]
  ): Lower[p.Expr] = {
    import d.*
    for {
      recvRef    <- byReference(scope, recv)
      self       <- asSelect(p.Expr.Alias(recvRef)).lower
      refArgs    <- args.traverse(byReference(scope, _))
      candidates <- implementationsOf(scope.inputs, scope.known.witnessed, sym).lower
      _ <-
        if (candidates.nonEmpty) ().success.lower
        else
          (s"Cannot devirtualise `${fullName(sym)}`: this compilation sees no class implementing it, " +
            "so there is nothing to compile into the kernel").fail.lower
      owner <- (sym.owner match {
        case c: JSymbol.ClassSymbol => Some(c)
        case _                      => None
      }).failIfEmpty(s"`${fullName(sym)}` is not owned by a class").lower
      _ <- stateFrom(scope.inputs, owner).flatMap {
        case None => ().success
        case Some(c) =>
          (s"Cannot devirtualise `${fullName(sym)}`: `${c.getSimpleName}` carries instance state " +
            s"(${stateNames(c)}), which the layout shared by its implementations has no room for").fail
      }.lower
      ownerSym = p.Sym(JavaTyper.structName(owner))
      _ <- found(
        Findings(
          dispatchClasses = ListSet(owner),
          owners = VectorMap(ownerSym -> ListSet(candidates.map(c => p.Sym(JavaTyper.structName(c._1)))*))
        )
      )
      taken <- lowerAll(candidates) { (cls, impl) =>
        for {
          _ <- found(
            Findings(
              dispatchClasses = ListSet(cls),
              fnSyms = ListSet(impl),
              callees = VectorMap(scope.self -> ListSet(impl))
            )
          )
          ls <- lengthArgsFor(scope, impl, argLengths).lower
          ss <- staticArgsFor(scope, impl).lower
        } yield (
          p.Sym(JavaTyper.structName(cls)),
          p.Sym(fullName(impl)),
          ls ++ ss,
          Option(impl.owner).collect { case o: JSymbol.ClassSymbol if o != cls => p.Sym(JavaTyper.structName(o)) }
        )
      }
      // implementations differ in the lengths and statics they take, so the call passes their union and each target picks
      extras   = taken.flatMap(_._3).distinct
      callee   = p.Sym(fullName(sym))
      prefix   = refArgs.indices.toList
      refCount = refArgs.size
      slot     = extras.zipWithIndex.map((t, i) => t -> (refCount + i)).toMap
      targets = taken.map((cls, impl, own, implReceiver) =>
        DispatchTarget(cls, impl, Some(prefix ::: own.map(slot)), implReceiver)
      )
      _      <- found(Findings(dispatch = VectorMap(callee -> ListSet(targets))))
      result <- spill(scope, p.Expr.Invoke(p.Type.FnRef(callee), Nil, Some(self), refArgs ++ extras, rtn), rtn)
    } yield p.Expr.Alias(if (rtn == p.Type.Unit0) p.Term.Unit0Const else result)
  }

  private def methodOf(inputs: Inputs, owner: TypeElement, call: MethodRef): Option[JSymbol.MethodSymbol] =
    inputs.elements.getAllMembers(owner).asScala.collectFirst {
      case m: JSymbol.MethodSymbol
          if !m.isStatic && m.getSimpleName.contentEquals(call.name) && descriptorOf(inputs, m) == call.desc =>
        m
    }

  def sourceTargets(
      inputs: Inputs,
      known: Findings
  )(call: MethodRef): Lower[List[DispatchTarget]] =
    ClassLayouts.structName(call.owner, inputs.classBytes).lower.flatMap { name =>
      (for {
        owner <- Option(inputs.elements.getTypeElement(name)).collect { case c: JSymbol.ClassSymbol => c }
        sym   <- methodOf(inputs, owner, call)
      } yield (owner, sym)) match {
        case None => Nil.success.lower
        case Some((owner, sym)) =>
          implementationsOf(inputs, known.witnessed, sym, Some(owner)).lower.flatMap { impls =>
            lowerAll(impls) { (cls, impl) =>
              val extras =
                inputs.hidden
                  .exists(h => h.statics.get(impl).exists(_.nonEmpty) || h.lengths.get(impl).exists(_.nonEmpty))
              if (extras)
                (s"`${fullName(impl)}` is a candidate receiver of `${call.repr}` but takes array lengths or static " +
                  "state that a call from bytecode cannot pass").fail.lower
              else
                found(Findings(dispatchClasses = ListSet(cls), fnSyms = ListSet(impl))).map(_ =>
                  DispatchTarget(
                    p.Sym(JavaTyper.structName(cls)),
                    p.Sym(fullName(impl)),
                    Some(List.range(0, call.arity))
                  )
                )
            }
          }
      }
    }
}
