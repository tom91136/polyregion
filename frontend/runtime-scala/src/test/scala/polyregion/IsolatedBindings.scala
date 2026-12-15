package polyregion

import java.net.{URL, URLClassLoader}
import java.nio.Buffer
import java.nio.ByteBuffer
import java.nio.file.Path
import java.nio.file.Paths
import scala.reflect.ClassTag

object IsolatedBindings {

  private val bindings: Array[URL] =
    Array(classOf[polyregion.jvm.Loader].getProtectionDomain.getCodeSource.getLocation)

  class Loader(blocked: Set[String]) extends URLClassLoader(bindings, ClassLoader.getPlatformClassLoader) {
    override def loadClass(name: String, resolve: Boolean): Class[?] =
      if (blocked.contains(name)) throw ClassNotFoundException(name) else super.loadClass(name, resolve)
  }

  def isolated(blocked: Set[String] = Set.empty): Session = Session(Loader(blocked))

  class Session(val loader: ClassLoader) {
    private def forName(className: String): Class[?] = Class.forName(className, true, loader)

    private def as[A: ClassTag](value: Any): A = value match { case a: A => a }

    @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
    private def call(className: String, method: String, args: (Class[?], AnyRef)*): AnyRef =
      forName(className).getMethod(method, args.map(_._1)*).invoke(null, args.map(_._2)*)

    @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
    def close(instance: AnyRef): Unit = instance.getClass.getMethod("close").invoke(instance)

    @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
    def openCompiler(): AnyRef = call("polyregion.jvm.compiler.Compiler", "create")
    @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
    def openPlatforms(): AnyRef = call("polyregion.jvm.runtime.Platforms", "create")

    @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
    def openLibrary(name: String): AnyRef = {
      val found = call(
        "polyregion.jvm.Loader",
        "searchAndCopyResourceIfNeeded",
        classOf[String] -> System.mapLibraryName(name),
        classOf[Path]   -> Paths.get(".")
      )
      val file = as[Path](as[java.util.Optional[?]](found).get).toAbsolutePath.toString
      call("polyregion.jvm.NativeLibrary", "load", classOf[String] -> file)
    }

    @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
    def handle(library: AnyRef): Long = library.getClass.getField("handle").getLong(library)

    @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
    def releaseNative(handle: Long): Unit = {
      val method = forName("polyregion.jvm.Natives").getDeclaredMethod("dynamicLibraryRelease0", classOf[Long])
      method.setAccessible(true)
      method.invoke(null, Long.box(handle))
    }

    @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
    def hostTriplet(compiler: AnyRef): String =
      as[String](compiler.getClass.getMethod("hostTriplet").invoke(compiler))

    @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
    def hostTriplet0(): String = {
      val method = forName("polyregion.jvm.compiler.Compiler").getDeclaredMethod("hostTriplet0")
      method.setAccessible(true)
      as[String](method.invoke(null))
    }

    def withCompiler[A](f: AnyRef => A): A = {
      val compiler = openCompiler()
      try f(compiler)
      finally close(compiler)
    }

    def withPlatforms[A](f: AnyRef => A): A = {
      val platforms = openPlatforms()
      try f(platforms)
      finally close(platforms)
    }

    def compilerTriplet(): String = withCompiler(hostTriplet(_))

    def platformsAddress(): Long =
      withPlatforms { p =>
        val buffer = ByteBuffer.allocateDirect(8)
        as[Long](p.getClass.getMethod("pointerOfDirectBuffer", classOf[Buffer]).invoke(p, buffer))
      }

    @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
    def dynamicPlatform(): AnyRef = withPlatforms(p => p.getClass.getMethod("Dynamic").invoke(p))

    def contextPlatformCount(): Int =
      java.lang.reflect.Array.getLength(call("polyregion.jvm.runtime.Context", "platforms"))
  }
}
