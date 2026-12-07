package polyregion

import polyregion.jvm.runtime.Context
import polyregion.scalalang.launch

import scala.annotation.compileTimeOnly

object offload {

  @compileTimeOnly("polyregion_interface:polyregion.core:polyregion.core.for_each")
  inline def for_each(n: Long, inline body: Long => Unit): Unit =
    launch.call[Unit]("polyregion.core:polyregion.core.for_each", Context.current(), n, body)

  @compileTimeOnly("polyregion_interface:polyregion.core:polyregion.core.for_each")
  inline def for_each(context: Context, n: Long, inline body: Long => Unit): Unit =
    launch.call[Unit]("polyregion.core:polyregion.core.for_each", context, n, body)

  @compileTimeOnly("polyregion_interface:polyregion.core:polyregion.core.transform_reduce")
  inline def transform_reduce[T](n: Long, init: T, inline map: Long => T, inline combine: (T, T) => T): T =
    launch.call[T]("polyregion.core:polyregion.core.transform_reduce", Context.current(), n, init, map, combine)

  @compileTimeOnly("polyregion_interface:polyregion.core:polyregion.core.transform_reduce")
  inline def transform_reduce[T](
      context: Context,
      n: Long,
      init: T,
      inline map: Long => T,
      inline combine: (T, T) => T
  ): T =
    launch.call[T]("polyregion.core:polyregion.core.transform_reduce", context, n, init, map, combine)

  @compileTimeOnly("polyregion_interface:polyregion.core:polyregion.core.transform_reduce_unordered")
  inline def transform_reduce_unordered[T](n: Long, init: T, inline map: Long => T, inline combine: (T, T) => T): T =
    launch.call[T](
      "polyregion.core:polyregion.core.transform_reduce_unordered",
      Context.current(),
      n,
      init,
      map,
      combine
    )

  @compileTimeOnly("polyregion_interface:polyregion.core:polyregion.core.transform_reduce_unordered")
  inline def transform_reduce_unordered[T](
      context: Context,
      n: Long,
      init: T,
      inline map: Long => T,
      inline combine: (T, T) => T
  ): T =
    launch.call[T]("polyregion.core:polyregion.core.transform_reduce_unordered", context, n, init, map, combine)

  inline def for_each(n0: Long, n1: Long, inline body: (Long, Long) => Unit): Unit =
    for_each(Math.multiplyExact(n0, n1), (i: Long) => body(i / n1, i % n1))

  @SuppressWarnings(Array("scalafix:PublicSignatures.primitive-run"))
  inline def for_each(n0: Long, n1: Long, n2: Long, inline body: (Long, Long, Long) => Unit): Unit =
    for_each(Math.multiplyExact(Math.multiplyExact(n0, n1), n2), (i: Long) => body(i / (n1 * n2), i / n2 % n1, i % n2))

  inline def for_each(context: Context, n0: Long, n1: Long, inline body: (Long, Long) => Unit): Unit =
    for_each(context, Math.multiplyExact(n0, n1), (i: Long) => body(i / n1, i % n1))

  @SuppressWarnings(Array("scalafix:PublicSignatures.primitive-run"))
  inline def for_each(context: Context, n0: Long, n1: Long, n2: Long, inline body: (Long, Long, Long) => Unit): Unit =
    for_each(
      context,
      Math.multiplyExact(Math.multiplyExact(n0, n1), n2),
      (i: Long) => body(i / (n1 * n2), i / n2 % n1, i % n2)
    )

  inline def transform_reduce[T](
      n0: Long,
      n1: Long,
      init: T,
      inline map: (Long, Long) => T,
      inline combine: (T, T) => T
  ): T =
    transform_reduce(Math.multiplyExact(n0, n1), init, (i: Long) => map(i / n1, i % n1), combine)

  @SuppressWarnings(Array("scalafix:PublicSignatures.primitive-run"))
  inline def transform_reduce[T](
      n0: Long,
      n1: Long,
      n2: Long,
      init: T,
      inline map: (Long, Long, Long) => T,
      inline combine: (T, T) => T
  ): T =
    transform_reduce(
      Math.multiplyExact(Math.multiplyExact(n0, n1), n2),
      init,
      (i: Long) => map(i / (n1 * n2), i / n2 % n1, i % n2),
      combine
    )

  inline def transform_reduce[T](
      context: Context,
      n0: Long,
      n1: Long,
      init: T,
      inline map: (Long, Long) => T,
      inline combine: (T, T) => T
  ): T =
    transform_reduce(context, Math.multiplyExact(n0, n1), init, (i: Long) => map(i / n1, i % n1), combine)

  @SuppressWarnings(Array("scalafix:PublicSignatures.primitive-run"))
  inline def transform_reduce[T](
      context: Context,
      n0: Long,
      n1: Long,
      n2: Long,
      init: T,
      inline map: (Long, Long, Long) => T,
      inline combine: (T, T) => T
  ): T =
    transform_reduce(
      context,
      Math.multiplyExact(Math.multiplyExact(n0, n1), n2),
      init,
      (i: Long) => map(i / (n1 * n2), i / n2 % n1, i % n2),
      combine
    )

  inline def transform_reduce_unordered[T](
      n0: Long,
      n1: Long,
      init: T,
      inline map: (Long, Long) => T,
      inline combine: (T, T) => T
  ): T =
    transform_reduce_unordered(Math.multiplyExact(n0, n1), init, (i: Long) => map(i / n1, i % n1), combine)

  @SuppressWarnings(Array("scalafix:PublicSignatures.primitive-run"))
  inline def transform_reduce_unordered[T](
      n0: Long,
      n1: Long,
      n2: Long,
      init: T,
      inline map: (Long, Long, Long) => T,
      inline combine: (T, T) => T
  ): T =
    transform_reduce_unordered(
      Math.multiplyExact(Math.multiplyExact(n0, n1), n2),
      init,
      (i: Long) => map(i / (n1 * n2), i / n2 % n1, i % n2),
      combine
    )

  inline def transform_reduce_unordered[T](
      context: Context,
      n0: Long,
      n1: Long,
      init: T,
      inline map: (Long, Long) => T,
      inline combine: (T, T) => T
  ): T =
    transform_reduce_unordered(context, Math.multiplyExact(n0, n1), init, (i: Long) => map(i / n1, i % n1), combine)

  @SuppressWarnings(Array("scalafix:PublicSignatures.primitive-run"))
  inline def transform_reduce_unordered[T](
      context: Context,
      n0: Long,
      n1: Long,
      n2: Long,
      init: T,
      inline map: (Long, Long, Long) => T,
      inline combine: (T, T) => T
  ): T =
    transform_reduce_unordered(
      context,
      Math.multiplyExact(Math.multiplyExact(n0, n1), n2),
      init,
      (i: Long) => map(i / (n1 * n2), i / n2 % n1, i % n2),
      combine
    )

  inline def task(inline body: () => Unit): Unit =
    for_each(1L, (_: Long) => body())

  inline def task(context: Context, inline body: () => Unit): Unit =
    for_each(context, 1L, (_: Long) => body())
}
