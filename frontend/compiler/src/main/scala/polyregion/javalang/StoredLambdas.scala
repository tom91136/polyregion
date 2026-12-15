package polyregion.javalang

import cats.syntax.all.*
import polyregion.ast.*
import polyregion.launch.CompileOptions

object StoredLambdas {

  def settings: Either[String, CompileOptions] =
    CompileOptions.fromEnvironment(key => sys.props.get(key).orElse(sys.env.get(key)))

  def options: Result[CompileOptions] =
    for {
      loaded <- settings.leftMap(CompilerException(_))
      _      <- if (loaded.roots.nonEmpty) ().success else "polyregion.library.path is not set".fail
    } yield loaded.copy(targets = (CompileOptions.Default.targets ::: loaded.targets).distinct)
}
