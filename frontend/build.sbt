// import org.typelevel.scalacoptions.ScalacOptions

import org.scalajs.linker.interface.{ESVersion, ModuleKind => SJSModuleKind, OutputPatterns}

lazy val minJdk = 17
// the runtime ships into applications that may still run Java 8
lazy val minRuntimeJdk = 8
lazy val buildJdk      = sys.props.getOrElse("java.specification.version", "0").split('.').last.toInt

Global / concurrentRestrictions := Seq(
  Tags.limit(Tags.CPU, java.lang.Runtime.getRuntime.availableProcessors),
  Tags.limit(Tags.Network, java.lang.Runtime.getRuntime.availableProcessors),
  Tags.limitAll(java.lang.Runtime.getRuntime.availableProcessors * 2)
)

ThisBuild / javafmtFormatterCompatibleJavaVersion := 17

Global / excludeLintKeys += assembly / artifact

Global / localCacheDirectory := (file("target") / "sbt-cache").getAbsoluteFile

// 0.x artefacts: a minor bump may break, a patch bump may not
ThisBuild / versionScheme := Some("early-semver")

lazy val nativeDir   = (file(".") / ".." / "native").getAbsoluteFile
lazy val bindingsDir = (nativeDir / "bindings" / "jvm").getAbsoluteFile
lazy val mavenDir    = (nativeDir / "out" / "maven").getAbsoluteFile

lazy val passJsDest  = settingKey[File]("Destination of the JS PolyPass source in the native tree.")
lazy val passDsoDest = settingKey[File]("Destination of the SN PolyPass DSO in the native tree.")

lazy val exportPassBundle = taskKey[File]("Build pass.js (fullLinkJS) and copy it into the native tree.")
lazy val exportPassDso    = taskKey[File]("Build the SN pass DSO (nativeLink) and copy it into the native tree.")
lazy val exportMavenRepo  = taskKey[File]("Publish the JVM SDK artefacts as a Maven repository in the native tree.")
lazy val genCodegen       = taskKey[Unit]("Run polyregion.ast.CodeGen to (re)generate native C++/JNI sources.")
lazy val genEw            = taskKey[Unit]("Run ewgen.Main to (re)generate the polyinvoke wrangler sources.")
lazy val censusFull       = taskKey[Unit]("Run the bytecode census over whole jars rather than the default sample.")
lazy val javaRelease      = settingKey[Int]("JDK release javac compiles against.")

lazy val polyregionTargets = settingKey[Seq[String]]("Offload targets as <target>@<arch>, handed to the Scala macros.")
lazy val polyregionOpt     = settingKey[String]("Optimisation level of offloaded code (O0, O1, O2, O3, Ofast).")
lazy val polyregionJit     = settingKey[Boolean]("Compile offloaded regions at run time instead of ahead of time.")
lazy val polyregionLibraryPath = settingKey[String]("Package roots the launch macros resolve interfaces against.")
lazy val polyregionCapabilities =
  settingKey[Seq[String]]("Package capabilities, optionally qualified as <capability>@<target>.")

def envValue(name: String): Option[String] = sys.env.get(name).map(_.trim).filter(_.nonEmpty)

def envList(name: String): Option[Seq[String]] =
  envValue(name).map(_.split(',').toSeq.map(_.trim).filter(_.nonEmpty)).filter(_.nonEmpty)

def defaultDist: File = {
  val os = sys.props("os.name").toLowerCase
  val arch = envValue("POLYREGION_ARCH").orElse(envValue("ARCH")).getOrElse {
    sys.props("os.arch") match {
      case "amd64" | "x86_64"              => "x86_64"
      case "aarch64" if os.contains("mac") => "arm64"
      case other                           => other
    }
  }
  val kind = if (os.contains("windows") || envValue("POLYREGION_LLVM_DYLIB").contains("OFF")) "static" else "dylib"
  nativeDir / "out" / s"polyregion-${envValue("BUILD_TYPE").getOrElse("Release")}-$arch-$kind-dist"
}

def distPackageRoots: Option[String] = {
  val nativeLibDirs = envValue("POLYREGION_NATIVE_LIB_DIR").toSeq.flatMap(_.split(java.io.File.pathSeparator))
  (nativeLibDirs.map(dir => file(dir.trim)) :+ (defaultDist / "lib"))
    .map(_ / "polyregion" / "packages")
    .find(_.isDirectory)
    .map(_.getAbsolutePath)
}

def packageCapabilities(roots: String): Seq[String] =
  Option(file(roots).listFiles()).toSeq.flatten.sortBy(_.getName).map(_ / "capabilities").filter(_.isFile).flatMap {
    manifest =>
      IO.read(manifest).split(',').toSeq.map(_.trim).filter(_.nonEmpty)
  }

lazy val polyregionLibrarySettings = Seq(
  polyregionLibraryPath := envValue("POLYFRONT_LIBRARY_PATH").orElse(distPackageRoots).getOrElse(""),
  polyregionCapabilities := envList("POLYFRONT_LIBRARY_CAPABILITIES").getOrElse(
    packageCapabilities(polyregionLibraryPath.value)
  )
)

lazy val polyregionEntries = Def.setting {
  polyregionTargets.value.map(target => s"polyregion.targets=$target") ++
    Seq(s"polyregion.opt=${polyregionOpt.value}", s"polyregion.jit=${polyregionJit.value}") ++
    Some(polyregionLibraryPath.value).filter(_.nonEmpty).map(path => s"polyregion.library.path=$path") ++
    polyregionCapabilities.value.map(capability => s"polyregion.library.capabilities=$capability")
}

def polyregionSettings(defaultTargets: Seq[String] = Seq("host@native")) = polyregionLibrarySettings ++ Seq(
  polyregionTargets := envList("POLYREGION_TARGETS").getOrElse(defaultTargets),
  polyregionOpt     := envValue("POLYREGION_OPT").getOrElse("O2"),
  polyregionJit     := envValue("POLYREGION_JIT").exists(_.toBooleanOption.contains(true)),
  scalacOptions += s"-Xmacro-settings:${polyregionEntries.value.mkString(",")}"
)

def findBdwgcPrefix: File = {
  val nativeDir = (file(".") / ".." / "native").getAbsoluteFile
  Option(nativeDir.listFiles())
    .map(_.toSeq)
    .getOrElse(Nil)
    .filter(_.isDirectory)
    .flatMap(b => Option((b / "vcpkg_installed").listFiles()).map(_.toSeq).getOrElse(Nil))
    .filter(d => d.isDirectory && !d.getName.startsWith("vcpkg"))
    .find(d => (d / "include" / "gc.h").exists || (d / "include" / "gc" / "gc.h").exists)
    .getOrElse(
      sys.error(
        "bdw-gc not found in any native/*/vcpkg_installed/<triplet>/. " +
          "Configure the native build first: cmake -S native -B native/build-<config>."
      )
    )
}

lazy val scala3Version = "3.8.4"
lazy val catsVersion   = "2.13.0"
lazy val munitVersion  = "1.3.4"

lazy val commonSettings = Seq(
  scalaVersion     := scala3Version,
  javaRelease      := minJdk,
  version          := "0.0.1-SNAPSHOT",
  organization     := "uk.ac.bristol.uob-hpc",
  organizationName := "University of Bristol",
  // compile / tpolecatExcludeOptions ++= ScalacOptions.defaultConsoleExclude,
  javacOptions ++=
    Seq(
      "-parameters",
      "-Xlint:all",
      "-XprintProcessorInfo",
      "-XprintRounds"
    ) ++ Seq("--release", javaRelease.value.toString),
//  scalacOptions ~= { options: Seq[String] =>
//    options.filterNot(
//      Set("-explain-types", "-explain")
//    )
//  },
  scalacOptions ++= Seq(                         //
    "-release:17",                               //
    "-no-indent",                                //
    "-Werror",                                   //
    "-deprecation",                              //
    "-feature",                                  //
    "-Wconf:cat=unchecked:error",                //
    "-Wconf:name=MatchCaseUnreachable:error",    //
    "-Wconf:name=PatternMatchExhaustivity:error" //
    // "-language:strictEquality"
  ),
  scalafmtDetailedError := true,
  scalafmtFailOnErrors  := true
)

lazy val nativeLibSettings =
  commonSettings ++ Seq(autoScalaLibrary := false, unmanagedResources / includeFilter := "*.so" || "*.dll" || "*.dylib")

def nativeCompilerInputFiles: Seq[File] =
  val nativeLibraries = sys.env
    .get("POLYREGION_NATIVE_LIB_DIR")
    .toSeq
    .flatMap(_.split(java.util.regex.Pattern.quote(java.io.File.pathSeparator)))
    .map(_.trim)
    .filter(_.nonEmpty)
    .flatMap(dir => Option(file(dir).listFiles()).toSeq.flatten)
    .filter(file => file.isFile && file.getName.contains("polyc-JNI"))
  val passPlugins = sys.env
    .get("POLYPASS_PLUGINS")
    .toSeq
    .flatMap(_.split(java.util.regex.Pattern.quote(java.io.File.pathSeparator)))
    .map(path => file(path.trim))
    .filter(file => file.isFile)
  (nativeLibraries ++ passPlugins).distinct

def nativeCompilerInputs(converter: xsbti.FileConverter): Seq[Attributed[xsbti.HashedVirtualFileRef]] =
  nativeCompilerInputFiles.map(file => Attributed.blank(converter.toVirtualFile(file.toPath)))

lazy val processorDigest = taskKey[String]("Digest of what the annotation processor runs on")

// kernels read JDK class files from the JVM that compiles them, so another JDK is another compilation
lazy val jdkIdentity: String =
  java.security.MessageDigest
    .getInstance("SHA-256")
    .digest(
      Seq("java.vm.vendor", "java.vm.version", "java.runtime.version", "java.home")
        .map(sys.props(_))
        .mkString("|")
        .getBytes
    )
    .map("%02x".format(_))
    .mkString

// regions lower while javac runs, so a rebuilt processor or native library must recompile the sources holding them
lazy val processorTracking = Seq(
  processorDigest := Def.uncached {
    val md = java.security.MessageDigest.getInstance("SHA-256")
    md.update(jdkIdentity.getBytes)
    (compiler / Compile / fullClasspath).value.foreach(a => md.update(a.data.contentHashStr.getBytes))
    nativeCompilerInputFiles
      .sortBy(_.getName)
      .foreach(f => md.update(s"${f.getName}:${f.length}:${f.lastModified}".getBytes))
    md.digest().map("%02x".format(_)).mkString
  },
  javacOptions += s"-Apolyregion.processorDigest=${processorDigest.value}"
)

lazy val nativeCompilerInputsTask =
  taskKey[Seq[Attributed[xsbti.HashedVirtualFileRef]]]("Native compiler libraries that participate in compile caching")

lazy val sdkPublishSettings = Seq(
  publishTo                              := Some(MavenCache("polyregion-sdk", mavenDir)),
  Compile / packageDoc / publishArtifact := false
)

lazy val `binding-jvm` = project.settings(
  commonSettings,
  sdkPublishSettings,
  javaRelease := minRuntimeJdk,
  javacOptions += "-Xlint:-options",
  name             := "binding-jvm",
  autoScalaLibrary := false
)

lazy val `runtime-java` = project
  .settings(
    commonSettings,
    sdkPublishSettings,
    javaRelease := minRuntimeJdk,
    javacOptions += "-Xlint:-options",
    name := "runtime-java",
    javacOptions ++= Seq("-proc:none"),
    autoScalaLibrary    := false,
    assembly / artifact := (assembly / artifact).value.withClassifier(Some("assembly"))
  )
  .dependsOn(`binding-jvm`)

lazy val `runtime-scala` = project
  .settings(
    commonSettings,
    sdkPublishSettings,
    polyregionSettings(),
    name := "runtime-scala",
    Test / unmanagedSources / excludeFilter := {
      val base = (Test / unmanagedSources / excludeFilter).value
      if (polyregionLibraryPath.value.isEmpty) base || "OffloadSurface.scala" else base
    },
    javacOptions ++= Seq("-proc:none"),
    Test / fork              := true,
    Test / parallelExecution := false,
    libraryDependencies ++= Seq(
      "org.scalameta" %% "munit" % munitVersion % Test
    ),
    assembly / artifact := (assembly / artifact).value.withClassifier(Some("assembly"))
  )
  .dependsOn(`binding-jvm`, compiler % Compile, codegen % Compile, `runtime-java` % Test)

lazy val ast = (projectMatrix in file("ast"))
  .settings(
    commonSettings,
    sdkPublishSettings,
    name                      := "ast",
    Compile / sourceDirectory := (ThisBuild / baseDirectory).value / "ast" / "src" / "main",
    scalacOptions ++=
      Seq("-Yretain-trees") ++
        Seq("-Xmax-inlines", "80"),
    libraryDependencies ++= Seq(
      "org.typelevel" %% "cats-core" % catsVersion
    )
  )
  .jvmPlatform(scalaVersions = Seq(scala3Version))
  .jsPlatform(scalaVersions = Seq(scala3Version))
  .nativePlatform(scalaVersions = Seq(scala3Version))

lazy val ewgen = project
  .in(file("ewgen"))
  .settings(
    commonSettings,
    name                := "ewgen",
    fork                := true,
    Compile / mainClass := Some("ewgen.Main"),
    libraryDependencies ++= Seq(
      "com.lihaoyi"                   %% "upickle"          % "4.4.3",
      "com.lihaoyi"                   %% "mainargs"         % "0.7.8",
      "com.softwaremill.sttp.client4" %% "core"             % "4.0.26",
      "org.apache.commons"             % "commons-compress" % "1.28.0",
      "org.scalameta"                 %% "munit"            % munitVersion % Test
    ),
    genEw := Def.uncached {
      Def.taskDyn {
        val outRoot = (nativeDir / "polyinvoke" / "thirdparty").getAbsoluteFile
        val cache   = target.value / "ewgen-cache"
        val work    = target.value / "ewgen-work"
        (Compile / runMain).toTask(s" ewgen.Main --out $outRoot --cache $cache --work $work")
      }.value
    }
  )

lazy val bindgen = project
  .in(file("bindgen"))
  .settings(
    commonSettings,
    sdkPublishSettings,
    name                                   := "bindgen",
    libraryDependencies += "org.scalameta" %% "munit" % munitVersion % Test
  )
  .dependsOn(ast.jvm(scala3Version))

lazy val codegen = project
  .in(file("codegen"))
  .settings(
    commonSettings,
    sdkPublishSettings,
    name                := "codegen",
    assembly / artifact := (assembly / artifact).value.withClassifier(Some("assembly")),
    scalacOptions ++=
      Seq("-Yretain-trees") ++
        Seq("-Xmax-inlines", "80"),
    Compile / mainClass := Some("polyregion.ast.CodeGen"),
    libraryDependencies ++= Seq(
      "com.lihaoyi"   %% "pprint" % "0.9.6",
      "org.scalameta" %% "munit"  % munitVersion % Test
    ),
    genCodegen := Def.uncached {
      (Compile / runMain).toTask(" polyregion.ast.CodeGen").value
    }
  )
  .dependsOn(ast.jvm(scala3Version), `binding-jvm`, bindgen)

lazy val pass = (projectMatrix in file("pass"))
  .settings(
    commonSettings,
    sdkPublishSettings,
    name := "pass",
    scalacOptions ++=
      Seq("-Yretain-trees") ++
        Seq("-Xmax-inlines", "80"),
    libraryDependencies ++= Seq(
      "org.scalameta" %% "munit" % munitVersion % Test
    )
  )
  .jvmPlatform(scalaVersions = Seq(scala3Version))
  .jsPlatform(
    scalaVersions = Seq(scala3Version),
    settings = Seq(
      scalaJSUseMainModuleInitializer := false,
      scalaJSLinkerConfig ~= { _.withModuleKind(SJSModuleKind.CommonJSModule) },
      passJsDest := nativeDir / "polyc" / "polypass.js",
      exportPassBundle := Def.uncached {
        import com.google.javascript.jscomp.{
          AbstractCommandLineRunner,
          CheckLevel,
          CompilationLevel,
          CompilerOptions,
          DiagnosticGroups,
          JSError,
          SortingErrorManager,
          WarningLevel,
          Compiler => ClosureCompiler,
          SourceFile => ClosureSourceFile
        }

        val _      = (Compile / fastLinkJS).value
        val srcDir = (Compile / fastLinkJS / scalaJSLinkerOutputDirectory).value
        val src    = srcDir / "main.js"
        val dst    = passJsDest.value
        val log    = streams.value.log

        // XXX Scala.js encodes `_` in JVM names as U+FF3F to avoid collisions with its own `_` usage;
        // Closure's parser then NPEs on the escape (`Cannot read field "features"`).
        val raw = IO.read(src).replace("\\uff3f", "_FF3F_")

        val defaultExterns = AbstractCommandLineRunner.getBuiltinExterns(CompilerOptions.Environment.BROWSER)
        val inputs         = java.util.Collections.singletonList(ClosureSourceFile.fromCode(src.getName, raw))

        def quietErrorManager(onReport: (CheckLevel, JSError) => Unit) = {
          val gen: SortingErrorManager.ErrorReportGenerator = (manager: SortingErrorManager) => {
            manager.getErrors.forEach(error => onReport(CheckLevel.ERROR, error))
            manager.getWarnings.forEach(error => onReport(CheckLevel.WARNING, error))
          }
          new SortingErrorManager(java.util.Collections.singleton(gen))
        }

        // XXX `exports.X = ...` are Scala.js @JSExportTopLevel surfaces
        val exportNames =
          """(?m)^exports\.([A-Za-z_$][\w$]*)\s*=""".r.findAllMatchIn(raw).map(_.group(1)).toSet
        val undeclared = scala.collection.mutable.Set.empty[String]
        val undefRe    = """variable (\S+) is undeclared""".r
        locally {
          val pre = new ClosureCompiler(System.err)
          pre.setErrorManager(quietErrorManager { (_, error) =>
            if (error.getType.key == "JSC_UNDEFINED_VARIABLE")
              undefRe.findFirstMatchIn(error.getDescription).foreach(m => undeclared += m.group(1))
          })
          val preOpts = new CompilerOptions
          preOpts.setLanguageIn(CompilerOptions.LanguageMode.ECMASCRIPT_NEXT)
          preOpts.setChecksOnly(true)
          preOpts.setWarningLevel(DiagnosticGroups.UNDEFINED_VARIABLES, CheckLevel.WARNING)
          pre.compile(defaultExterns, inputs, preOpts)
        }
        // XXX `exports` is the CJS module slot we always seed; everything else is a host-supplied global.
        val hostGlobals = (undeclared.toSet - "exports").toSeq.sorted
        val externsBody =
          (Seq("/** @externs */", "var exports = {};") ++
            exportNames.toSeq.sorted.map(n => s"exports.$n = function() {};") ++
            hostGlobals.map(n => s"var $n;")).mkString("\n")

        val opts = new CompilerOptions
        CompilationLevel.ADVANCED_OPTIMIZATIONS.setOptionsForCompilationLevel(opts)
        WarningLevel.QUIET.setOptionsForWarningLevel(opts)
        opts.setLanguageIn(CompilerOptions.LanguageMode.ECMASCRIPT_NEXT)
        opts.setLanguageOut(CompilerOptions.LanguageMode.ECMASCRIPT_2015)

        val gcc = new ClosureCompiler(System.err)
        gcc.setErrorManager(quietErrorManager { (level, error) =>
          if (level == CheckLevel.ERROR) log.error(error.toString)
        })
        val externs = new java.util.ArrayList[ClosureSourceFile]
        externs.addAll(defaultExterns)
        externs.add(ClosureSourceFile.fromCode("polyregion-externs.js", externsBody))
        val result = gcc.compile(externs, inputs, opts)
        if (!result.success || result.errors.size > 0)
          sys.error(s"Closure ADVANCED failed (${result.errors.size} errors)")
        IO.write(dst, gcc.toSource)
        log.info(
          s"pass bundle: $dst (${dst.length() / 1024} KB; ${exportNames.size} exports, ${hostGlobals.size} host bindings)"
        )
        dst
      }
    )
  )
  .nativePlatform(
    scalaVersions = Seq(scala3Version),
    settings = Seq(
      nativeConfig := Def.uncached {
        // XXX the plugin default is cached across checkouts without LLVM_BIN in its key, so resolve clang here
        val cfg = nativeConfig.value
          .withClang(scala.scalanative.build.Discover.clang())
          .withClangPP(scala.scalanative.build.Discover.clangpp())
        val gcPrefix = findBdwgcPrefix
        val isMac    = scala.util.Properties.isMac
        val isWin    = scala.util.Properties.isWin

        // XXX macOS uses ld64.lld, no ICF so releaseFull, others have ICF so releaseFast for max folding
        val mode =
          if (isMac) scala.scalanative.build.Mode.releaseFull
          else scala.scalanative.build.Mode.releaseFast

        val gcLpath = "-L" + (gcPrefix / "lib").getAbsolutePath
        val linkOpts: Seq[String] = if (isWin) {
          // Windows hides non-exported symbols via @exported / __declspec(dllexport).
          Seq(gcLpath, "-Wl,/opt:icf,/opt:ref", "-Wl,/debug:none")
        } else {
          val exportFiles = List("polypass-exports.txt", "polypackage-exports.txt").map { name =>
            val f = nativeDir / "polyc" / "generated" / name
            if (!f.exists)
              sys.error(s"Scala Native exports list missing: $f - run `sbt genCodegen` to regenerate")
            f
          }
          val exportsList = exportFiles.flatMap(file => IO.readLines(file)).map(_.trim).filter(_.nonEmpty).distinct
          val exportsDir  = (Compile / target).value / "polypass-exports"
          IO.createDirectory(exportsDir)
          if (isMac) {
            val f = exportsDir / "polypass-exports.txt"
            IO.write(f, exportsList.map("_" + _).mkString("", "\n", "\n"))
            Seq(
              gcLpath,
              "-Wl,-exported_symbols_list," + f.getAbsolutePath,
              "-Wl,-dead_strip",
              "-Wl,-dead_strip_dylibs",
              "-Wl,-x",
              "-Wl,-no_function_starts"
            )
          } else {
            val f = exportsDir / "polypass-exports.ver"
            IO.write(f, "{\n  global:\n    polypass_*;\n    polypackage_*;\n  local:\n    *;\n};\n")
            // --undefined roots survive SN's --start-lib/--end-lib lazy archives.
            val keepRoots = exportsList.map("-Wl,--undefined=" + _)
            val stripFlag =
              if (Option(System.getenv("POLYREGION_POLYPASS_NO_STRIP")).exists(_.trim.nonEmpty)) Nil
              else Seq("-Wl,-s")
            Seq(
              gcLpath,
              "-fuse-ld=lld",
              "-Wl,--icf=all",
              "-static-libstdc++",
              "-static-libgcc",
              "-Wl,--version-script=" + f.getAbsolutePath
            ) ++ keepRoots ++
              Seq("-Wl,--gc-sections") ++ stripFlag
          }
        }

        val sysrootFlag = Option(System.getenv("CMAKE_SYSROOT"))
          .map(_.trim)
          .filter(_.nonEmpty)
          .map(s => Seq(s"--sysroot=$s"))
          .getOrElse(Nil)

        val polyregionArch = Option(System.getenv("POLYREGION_ARCH")).map(_.trim).filter(_.nonEmpty)
        val hostArch       = System.getProperty("os.arch")
        def norm(a: String) = a.toLowerCase match {
          case "amd64" | "x86_64"  => "x86_64"
          case "arm64" | "aarch64" => "arm64"
          case other               => other
        }
        val targetTriple: Option[String] = polyregionArch
          .filter(a => norm(a) != norm(hostArch))
          .flatMap { a =>
            val n = norm(a)
            if (isMac) Some(s"$n-apple-darwin")
            else if (isWin) Some(if (n == "x86_64") "x86_64-pc-windows-msvc" else "aarch64-pc-windows-msvc")
            else Some(if (n == "x86_64") "x86_64-unknown-linux-gnu" else "aarch64-unknown-linux-gnu")
          }
        val crossFlag = targetTriple.map(t => Seq("-target", t)).getOrElse(Nil)

        val withTriple = targetTriple.fold(cfg)(cfg.withTargetTriple(_))

        val nproc       = java.lang.Runtime.getRuntime.availableProcessors
        val thinLtoFlag = if (!isMac && !isWin) Seq(s"-Wl,--threads=$nproc", "-Wl,--lto-O2") else Nil

        withTriple
          .withMode(mode)
          .withLTO(scala.scalanative.build.LTO.thin)
          .withGC(scala.scalanative.build.GC.boehm)
          .withMultithreading(false)
          .withCheckFeatures(false)
          .withBuildTarget(scala.scalanative.build.BuildTarget.libraryDynamic)
          .withCompileOptions(
            // XXX scala-native's dylib_init.c calls getenv; MSVC ucrt deprecates it so silence it on Windows.
            // empty value (not =1) to match SN's own `#define _CRT_SECURE_NO_WARNINGS`, else -Wmacro-redefined
            sysrootFlag ++ crossFlag ++ cfg.compileOptions ++ Seq("-I", (gcPrefix / "include").getAbsolutePath) ++
              (if (isWin) Seq("-D_CRT_SECURE_NO_WARNINGS=") else Nil)
          )
          // XXX scala-native 0.5.12 eh.cpp calls std::abort without <cstdlib>, which LLVM 23 libc++ on macOS no longer includes
          .withCppOptions(cfg.cppOptions ++ Seq("-include", "cstdlib"))
          // XXX macOS ld64 picks the first match so we must prepend
          .withLinkingOptions(sysrootFlag ++ crossFlag ++ thinLtoFlag ++ linkOpts ++ cfg.linkingOptions)
      },
      passDsoDest := nativeDir / "polyc" / (
        if (scala.util.Properties.isWin) "libpolypass.dll"
        else if (scala.util.Properties.isMac) "libpolypass.dylib"
        else "libpolypass.so"
      ),
      exportPassDso := Def.uncached {
        val src = fileConverter.value.toPath((Compile / nativeLink).value).toFile
        val dst = passDsoDest.value
        IO.copyFile(src, dst)
        streams.value.log.info(s"pass DSO: $dst (${dst.length() / 1024} KB)")
        dst
      }
    )
  )
  .dependsOn(ast)

lazy val compiler = project
  .settings(
    commonSettings,
    sdkPublishSettings,
    polyregionLibrarySettings,
    name        := "compiler",
    Test / fork := true,
    Test / javaOptions += s"-Dpolyregion.library.path=${polyregionLibraryPath.value}",
    assembly / artifact := (assembly / artifact).value.withClassifier(Some("assembly")),
    javacOptions ++= Seq("-proc:none"),
    scalacOptions ~= (_.filterNot(_.startsWith("-release:"))),
    scalacOptions ++=
      Seq("-Xunchecked-java-output-version", "17") ++
        Seq("-Wconf:cat=deprecation&origin=sun\\.misc\\.Unsafe.*:silent") ++
        Seq("-Yretain-trees") ++
        Seq("-Xmax-inlines", "80"),
    libraryDependencies ++= Seq(
      "net.bytebuddy"  % "byte-buddy" % "1.18.11",
      "com.lihaoyi"   %% "pprint"     % "0.9.6",
      "org.scalameta" %% "munit"      % munitVersion % Test,
      // the IR tier reads class files through Vineflower's Statement/Exprent tree, which is no stable API
      ("org.vineflower"  % "vineflower"      % "1.12.0").classifier("slim"),
      "org.scala-lang"  %% "scala3-compiler" % scala3Version % Test,
      "com.google.guava" % "guava"           % "33.5.0-jre"  % Test
    ),
    censusFull := Def.uncached {
      Def.taskDyn {
        System.setProperty("polyregion.bytecode.census", "full")
        (Test / testOnly).toTask(" polyregion.javalang.BytecodeCensusSuite")
      }.value
    }
  )
  .dependsOn(ast.jvm(scala3Version), pass.jvm(scala3Version), `binding-jvm`, codegen, `runtime-java`)

lazy val jitShaded = "polyregion.shaded"

lazy val `runtime-java-jit` = project
  .settings(
    commonSettings,
    sdkPublishSettings,
    name                                   := "runtime-java-jit",
    autoScalaLibrary                       := false,
    Compile / packageSrc / publishArtifact := false,
    exportJars                             := false,
    assembly / fullClasspath               := (compiler / Runtime / fullClasspath).value,
    assembly / assemblyExcludedJars := (assembly / fullClasspath).value.filter { entry =>
      val jar = entry.data.name
      jar.startsWith("runtime-java_") || jar.startsWith("binding-jvm_")
    },
    assembly / assemblyJarName := s"${name.value}_3-${version.value}.jar",
    assembly / assemblyShadeRules :=
      Seq(
        "scala",
        "cats",
        "pprint",
        "fansi",
        "sourcecode",
        "geny",
        "org.jetbrains",
        "net.bytebuddy",
        "net.fabricmc",
        "org.vineflower"
      ).map(pkg => ShadeRule.rename(s"$pkg.**" -> s"$jitShaded.$pkg.@1").inAll),
    assembly / assemblyMergeStrategy := {
      case PathList("META-INF", "services", _*)       => MergeStrategy.concat
      case PathList("META-INF", _*)                   => MergeStrategy.discard
      case path if path.endsWith("module-info.class") => MergeStrategy.discard
      case _                                          => MergeStrategy.first
    },
    Compile / packageBin := assembly.value,
    pomPostProcess := { node =>
      import scala.xml.*
      import scala.xml.transform.*
      new RuleTransformer(new RewriteRule {
        override def transform(n: Node): Seq[Node] = n match {
          case e: Elem if e.label == "dependency" && (e \ "artifactId").text.startsWith("compiler") => Seq.empty
          case other                                                                                => other
        }
      }).transform(node).head
    }
  )
  .dependsOn(`runtime-java`, compiler)

lazy val cudaSuites =
  Set(
    "ArrayMemberSuite.scala",
    "AssertSuite.scala",
    "CellSuite.scala",
    "ClosureDeviceSuite.scala",
    "CudaAliasSuite.scala",
    "CudaExactIntrinsicSuite.scala",
    "CudaHostArraySuite.scala",
    "CudaIntrinsicBase.scala",
    "CudaIntrinsicSuite.scala",
    "DevirtSuite.scala",
    "ExceptionClassSuite.scala",
    "ParCudaSuite.scala",
    "RangeAccessSuite.scala",
    "RangeFoldSuite.scala",
    "RangeLengthSuite.scala",
    "RangeMembershipSuite.scala",
    "RangeQuerySuite.scala",
    "RangeStepSuite.scala",
    "RangeSumSuite.scala",
    "ReceiverSuite.scala",
    "RecursionSuite.scala",
    "RuntimeLoweringSuite.scala",
    "SpectraLaunchSuite.scala",
    "TwinSuite.scala"
  )
lazy val cudaSuiteSupport =
  Set(
    "BaseSuite.scala",
    "ClosureFixtures.scala",
    "CudaProbe.scala",
    "DevirtFixtures.scala",
    "HostArrayBase.scala",
    "ParCases.scala",
    "RangeSuiteBase.scala",
    "Toggles.scala"
  ) ++
    spectraSuiteBase
lazy val hipSuites        = Set("SpectraHipLaunchSuite.scala")
lazy val spectraSuiteBase = Set("SpectraLaunchBase.scala", "SpectraRaw.scala", "LaunchPoint.scala")

def compilerTestsuiteSettings(projectName: String) = Seq(
  fork                      := true,
  Test / parallelExecution  := false,
  Test / testForkedParallel := false,
  Test / javaOptions += Def.uncached(s"-XX:ErrorFile=${target.value}/hs_err_pid%p.log"),
  nativeCompilerInputsTask := Def.uncached {
    nativeCompilerInputs(fileConverter.value)
  },
  Test / unmanagedJars ++= nativeCompilerInputsTask.value,
  javacOptions ++= Seq("-proc:none"),
  commands += Command.command("testUntilFailed") { state =>
    s"$projectName/testFull" :: "testUntilFailed" :: state
  },
  name := projectName,
  scalacOptions ++= Seq(
    "-Yretain-trees", // XXX for the test kernels
    s"-Xmacro-settings:polyregion.jdk=$jdkIdentity"
  ),
  libraryDependencies ++= Seq(
    "org.scalameta" %% "munit" % munitVersion % Test
  )
)

lazy val `compiler-testsuite-helpers` = project
  .settings(
    commonSettings,
    javaRelease := minRuntimeJdk,
    javacOptions ++= Seq("-Xlint:-options", "-g"),
    name             := "compiler-testsuite-helpers",
    autoScalaLibrary := false,
    exportJars       := true
  )

lazy val `compiler-testsuite-scala` = project
  .settings(
    commonSettings,
    polyregionSettings(),
    compilerTestsuiteSettings("compiler-testsuite-scala"),
    Test / unmanagedSources / excludeFilter ~= (_ || new SimpleFileFilter(file =>
      cudaSuites(file.getName) || hipSuites(file.getName) || spectraSuiteBase(file.getName)
    ))
  )
  .dependsOn(`runtime-scala`, `compiler-testsuite-helpers` % Test)

def deviceSuiteProject(
    projectName: String,
    targets: Seq[String],
    suites: Set[String],
    support: Set[String],
    packageSuites: Set[String]
) =
  Project(projectName, file(projectName))
    .settings(
      commonSettings,
      polyregionSettings(targets),
      compilerTestsuiteSettings(projectName),
      Test / javaOptions ++= Seq(
        s"-Dpolyregion.targets=${polyregionTargets.value.mkString(",")}",
        s"-Dpolyregion.library.path=${polyregionLibraryPath.value}",
        s"-Dpolyregion.library.capabilities=${polyregionCapabilities.value.mkString(",")}"
      ),
      Test / unmanagedSourceDirectories := Seq(
        (ThisBuild / baseDirectory).value / "compiler-testsuite-scala" / "src" / "test" / "scala"
      ),
      Test / unmanagedSources / includeFilter := new SimpleFileFilter(file =>
        suites(file.getName) || support(file.getName)
      ),
      Test / unmanagedSources ++= {
        if (polyregionLibraryPath.value.isEmpty) Nil
        else
          Seq(
            (ThisBuild / baseDirectory).value / ".." / "spectra" / "generated" / "scala" / "polyregion" / "spectra.scala"
          )
      },
      Test / unmanagedSources / excludeFilter := {
        val base = (Test / unmanagedSources / excludeFilter).value
        if (polyregionLibraryPath.value.isEmpty) base || new SimpleFileFilter(file => packageSuites(file.getName))
        else base
      }
    )
    .dependsOn(`runtime-scala`, `compiler-testsuite-helpers` % Test)

def cudaSuiteProject(projectName: String, targets: Seq[String]) =
  deviceSuiteProject(projectName, targets, cudaSuites, cudaSuiteSupport, spectraSuiteBase + "SpectraLaunchSuite.scala")

lazy val `compiler-testsuite-cuda`      = cudaSuiteProject("compiler-testsuite-cuda", Seq("host@native", "cuda@sm_80"))
lazy val `compiler-testsuite-cuda-host` = cudaSuiteProject("compiler-testsuite-cuda-host", Seq("host@native"))

lazy val `compiler-testsuite-spectra` =
  deviceSuiteProject(
    "compiler-testsuite-spectra",
    Seq("host@native"),
    Set("SpectraLaunchSuite.scala"),
    spectraSuiteBase,
    spectraSuiteBase + "SpectraLaunchSuite.scala"
  )

lazy val `compiler-testsuite-hip` =
  deviceSuiteProject(
    "compiler-testsuite-hip",
    Seq("host@native", "hip@gfx1036"),
    hipSuites,
    spectraSuiteBase,
    hipSuites ++ spectraSuiteBase
  )

def processorOptions(entries: Seq[String]): Seq[String] =
  entries
    .filterNot(_.startsWith("polyregion.jit="))
    .map(entry => entry.takeWhile(_ != '=') -> entry.dropWhile(_ != '=').drop(1))
    .foldLeft(Vector.empty[(String, Vector[String])]) { case (acc, (key, value)) =>
      val at = acc.indexWhere(_._1 == key)
      if (at < 0) acc :+ (key -> Vector(value)) else acc.updated(at, key -> (acc(at)._2 :+ value))
    }
    .map { case (key, values) => s"-A$key=${values.mkString(",")}" }

lazy val javaSuiteSettings = processorTracking ++ polyregionSettings() ++ Seq(
  autoScalaLibrary := false,
  javacOptions ++= (if (buildJdk >= 21) Seq("-proc:full") else Nil),
  javacOptions += "-Apolyregion.deferErrors=true",
  javacOptions ++= processorOptions(polyregionEntries.value),
  (Test / javaHome)                      := Some(file(sys.props("java.home"))),
  libraryDependencies += "com.github.sbt" % "junit-interface" % "0.13.3" % Test,
  fork                                   := true,
  Test / javaOptions += "-ea",
  Test / javaOptions += s"-Dpolyregion.processorOptions=${processorOptions(polyregionEntries.value).mkString(" ")}",
  Test / javaOptions += s"-Dpolyregion.platform=${envValue("POLYRT_PLATFORM").getOrElse("")}",
  Test / parallelExecution := false
)

lazy val `compiler-testsuite-java` = project
  .settings(
    commonSettings,
    javaSuiteSettings,
    name := "compiler-testsuite-java",
    Test / unmanagedSources ++= {
      if (polyregionLibraryPath.value.isEmpty) Nil
      else
        Seq((ThisBuild / baseDirectory).value / ".." / "spectra" / "generated" / "java" / "polyregion" / "Spectra.java")
    },
    Test / unmanagedSources / excludeFilter := {
      val base = (Test / unmanagedSources / excludeFilter).value
      if (polyregionLibraryPath.value.isEmpty) base || "SpectraLaunchTest.java" else base
    },
    Test / javaOptions += {
      val artefacts =
        Seq((`runtime-java` / Compile / classDirectory).value, (`binding-jvm` / Compile / classDirectory).value)
      s"-Dpolyregion.runtimeArtefacts=${artefacts.mkString(java.io.File.pathSeparator)}"
    },
    Test / javaOptions += {
      val converter = fileConverter.value
      val classpath = (Test / fullClasspath).value.map(a => converter.toPath(a.data).toString)
      s"-Dpolyregion.hostClasspath=${classpath.mkString(java.io.File.pathSeparator)}"
    }
  )
  .dependsOn(`runtime-java`, compiler % Test, `compiler-testsuite-helpers` % Test)

lazy val forwardSuiteJdk = 21

lazy val `compiler-testsuite-java21` = project
  .settings(
    commonSettings,
    javaSuiteSettings,
    name        := "compiler-testsuite-java21",
    javaRelease := forwardSuiteJdk,
    Test / unmanagedSourceDirectories := {
      val root = (Test / sourceDirectory).value
      if (buildJdk >= forwardSuiteJdk) Seq(root / "java")
      else {
        sLog.value.info(s"compiler-testsuite-java21 needs JDK $forwardSuiteJdk, found $buildJdk: skipping")
        Nil
      }
    }
  )
  .dependsOn(`runtime-java`, compiler % Test, `compiler-testsuite-java` % "test->test")

lazy val mainCls = Some("polyregion.examples.CheckApi")

lazy val `examples-scala` = project
  .settings(
    commonSettings,
    polyregionSettings(),
    name := "examples-scala",
    fork := true,
    nativeCompilerInputsTask := Def.uncached {
      nativeCompilerInputs(fileConverter.value)
    },
    Compile / unmanagedJars ++= nativeCompilerInputsTask.value,
    Compile / mainClass  := mainCls,
    assembly / mainClass := mainCls,
    scalacOptions ++= Seq("-Yretain-trees"),
    libraryDependencies ++= Seq(
      "com.github.pathikrit"   %% "better-files"               % "3.9.2",
      "org.scala-lang.modules" %% "scala-parallel-collections" % "1.2.0"
    )
  )
  .dependsOn(`runtime-scala`)

lazy val `benchmarks-scala` = project
  .enablePlugins(JmhPlugin)
  .settings(
    commonSettings,
    polyregionSettings(),
    name := "benchmarks-scala",
    fork := true,
    nativeCompilerInputsTask := Def.uncached {
      nativeCompilerInputs(fileConverter.value)
    },
    Compile / unmanagedJars ++= nativeCompilerInputsTask.value,
    Compile / mainClass  := Some("polyregion.benchmarks.Main"),
    assembly / mainClass := Some("polyregion.benchmarks.Main"),
    scalacOptions ++= Seq("-Yretain-trees"),
    libraryDependencies ++= Seq(
      "net.openhft" % "affinity" % "2026.2"
      // "org.scala-lang.modules" %% "scala-parallel-collections" % "1.0.4"
    )
  )
  .dependsOn(`runtime-scala`)

lazy val root = project
  .in(file("."))
  .settings(
    commonSettings,
    exportMavenRepo := Def.uncached {
      Def.taskDyn {
        IO.delete(mavenDir)
        Def.sequential(
          ast.jvm(scala3Version) / publish,
          pass.jvm(scala3Version) / publish,
          bindgen / publish,
          `binding-jvm` / publish,
          codegen / publish,
          compiler / publish,
          `runtime-java` / publish,
          `runtime-scala` / publish,
          `runtime-java-jit` / publish,
          Def.task(mavenDir)
        )
      }.value
    }
  )
  .aggregate(
    `binding-jvm`,
    bindgen,
    codegen,
    ewgen,
    `runtime-scala`,
    `runtime-java`,
    `runtime-java-jit`,
    compiler,
    `compiler-testsuite-helpers`,
    `compiler-testsuite-scala`,
    `compiler-testsuite-cuda`,
    `compiler-testsuite-cuda-host`,
    `compiler-testsuite-spectra`,
    `compiler-testsuite-hip`,
    `compiler-testsuite-java`,
    `compiler-testsuite-java21`,
    `examples-scala`,
    `benchmarks-scala`
  )
  .aggregate(ast.projectRefs*)
  .aggregate(pass.projectRefs*)
