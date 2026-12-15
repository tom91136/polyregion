package polyregion.javalang

import com.sun.tools.javac.code.Symbol as JSymbol
import polyregion.bytecode.StubAnnotations

import scala.jdk.CollectionConverters.*

object InterfaceStub {

  def identityOf(sym: JSymbol): Option[String] =
    sym.getAnnotationMirrors.asScala.collectFirst {
      case annotation if annotation.getAnnotationType.toString == StubAnnotations.Interface =>
        annotation.getElementValues.asScala.values.headOption.map(_.getValue.toString)
    }.flatten

  def linearisedOf(sym: JSymbol): Option[(String, Int, Int)] =
    sym.getAnnotationMirrors.asScala.collectFirst {
      case annotation if annotation.getAnnotationType.toString == StubAnnotations.Linearised =>
        val values = annotation.getElementValues.asScala.map { (key, value) =>
          key.getSimpleName.toString -> value.getValue.toString
        }.toMap
        for {
          identity <- values.get("value")
          rank     <- values.get("rank").map(_.toInt)
          map      <- values.get("map").map(_.toInt)
        } yield (identity, rank, map)
    }.flatten
}
