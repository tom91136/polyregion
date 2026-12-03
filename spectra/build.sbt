ThisBuild / scalaVersion := "3.8.4"

Global / localCacheDirectory := (file("target") / "sbt-cache").getAbsoluteFile

lazy val genSpectra          = taskKey[Unit]("Generate the Spectra interfaces and C++ API tests.")
lazy val genSpectraInterface = taskKey[Unit]("Generate only the Spectra interface package.")

lazy val commonSettings = Seq(
  scalafmtDetailedError := true,
  scalafmtFailOnErrors  := true,
  scalacOptions ++= Seq(
    "-release:17",
    "-no-indent",
    "-Werror",
    "-deprecation",
    "-Wconf:cat=unchecked:error",
    "-Wconf:name=MatchCaseUnreachable:error",
    "-Wconf:name=PatternMatchExhaustivity:error"
  ),
  publish / skip := true
)

lazy val polyregionMaven: File = {
  val repo = sys.props.get("polyregion.maven").map(path => file(path)).getOrElse {
    val dist = sys.props
      .get("polyregion.dist")
      .orElse(sys.env.get("POLYREGION_DIST"))
      .getOrElse(sys.error("Set -Dpolyregion.maven or -Dpolyregion.dist (or POLYREGION_DIST) to a Polyregion JVM SDK"))
    file(dist) / "share" / "polyregion" / "maven"
  }
  if (!repo.isDirectory) sys.error(s"Polyregion JVM SDK not found at $repo")
  repo
}

lazy val polyregionSdk = settingKey[String]("Maven repository of the Polyregion JVM SDK.")

lazy val polyregionVersion: String =
  Option((polyregionMaven / "uk" / "ac" / "bristol" / "uob-hpc" / "bindgen_3").listFiles())
    .map(_.filter(_.isDirectory).map(_.getName).toList) match {
    case Some(version :: Nil) => version
    case other                => sys.error(s"Expected one bindgen version in $polyregionMaven, found $other")
  }

lazy val polyregionSdkDigest: String = {
  val files = (polyregionMaven ** "*").get().filter(_.isFile).sortBy(_.getPath)
  Hash.toHex(Hash(files.map(f => s"${f.getPath} ${Hash.toHex(Hash(f))}").mkString("\n"))).take(16)
}

lazy val sdkSettings = Seq(
  polyregionSdk := polyregionMaven.getAbsolutePath,
  csrResolvers := {
    val sdk = MavenCache("polyregion-sdk", file(polyregionSdk.value))
    sdk +: csrResolvers.value.filterNot(_.name == "local")
  },
  updateCacheName := s"${updateCacheName.value}_${Hash.toHex(Hash(polyregionSdk.value)).take(8)}_$polyregionSdkDigest"
)

lazy val api = Project("spectraApi", file("test/scala"))
  .settings(
    commonSettings,
    sdkSettings,
    name                                           := "spectra-api",
    libraryDependencies += "uk.ac.bristol.uob-hpc" %% "runtime-scala" % polyregionVersion,
    Compile / unmanagedSources ++= Seq(
      file("generated/scala/polyregion/spectra.scala"),
      file("test/scala/polyregion/InterfaceSurfaceCheck.scala"),
      file("test/scala/polyregion/check_surface.scala")
    )
  )

lazy val javaApi = Project("spectraJavaApi", file("test/java"))
  .settings(
    commonSettings,
    sdkSettings,
    name             := "spectra-java-api",
    autoScalaLibrary := false,
    crossPaths       := false,
    javacOptions ++= Seq("--release", "8", "-Xlint:all,-options", "-Werror", "-proc:none"),
    libraryDependencies += "uk.ac.bristol.uob-hpc" %% "runtime-java" % polyregionVersion,
    Compile / unmanagedSources ++= Seq(
      file("generated/java/polyregion/Spectra.java"),
      file("test/java/polyregion/check_surface.java")
    )
  )

lazy val spectra = Project("spectra", file("."))
  .settings(
    commonSettings,
    sdkSettings,
    name := "spectra",
    libraryDependencies ++= Seq(
      "uk.ac.bristol.uob-hpc" %% "bindgen" % polyregionVersion,
      "org.scalameta"         %% "munit"   % "1.3.4" % Test
    ),
    genSpectra := Def.uncached {
      Def.taskDyn {
        val root = baseDirectory.value.getAbsolutePath
        (Compile / runMain).toTask(s" polyregion.spectra.SpectraCodeGen $root")
      }.value
    },
    genSpectraInterface := Def.uncached {
      Def.taskDyn {
        val root = baseDirectory.value.getAbsolutePath
        (Compile / runMain).toTask(s" polyregion.spectra.SpectraCodeGen $root --interface")
      }.value
    }
  )
  .aggregate(api, javaApi)
