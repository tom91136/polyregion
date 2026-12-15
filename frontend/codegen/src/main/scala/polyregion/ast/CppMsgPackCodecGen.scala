package polyregion.ast

import cats.syntax.all.*
import polyregion.ast.CppStructGen.*

import scala.annotation.tailrec

private object CppMsgPackCodecGen {

  enum Schema {
    case Program, Package, Interface, PackageWire, CompileWire

    def hash: String = this match {
      case Program             => "ProgramHash"
      case Package | Interface => "PackageHash"
      case PackageWire         => "PackageWireHash"
      case CompileWire         => "CompileWireHash"
    }

    def label: String = this match {
      case Program     => "Program"
      case Package     => "Package"
      case Interface   => "Interface"
      case PackageWire => "package-service wire"
      case CompileWire => "native compile wire"
    }
  }

  enum WireFormat {
    case Raw
    case Versioned(schema: Schema, payloadLabel: String)
  }

  object Root {
    inline def raw[T: {ToCppType, MsgPack.Codec}](stem: String): Root =
      Root(stem, summon[ToCppType[T]](), WireFormat.Raw)

    inline def versioned[T: {ToCppType, MsgPack.Codec}](
        stem: String,
        schema: Schema,
        payloadLabel: String
    ): Root =
      Root(stem, summon[ToCppType[T]](), WireFormat.Versioned(schema, payloadLabel))
  }

  case class Root(stem: String, tpe: CppType, format: WireFormat)

  case class Reachable(standalone: Set[String], fields: Set[String])

  def reachable(structs: List[StructNode], roots: List[Root]): Reachable = {
    def flatten(s: StructNode): List[StructNode] = s :: s.variants.flatMap(flatten(_))
    def refs(t: CppType): List[String] =
      if (t.kind == CppType.Kind.StdLib) t.ctors.flatMap(refs(_)) else t.ref() :: Nil
    val nodes = structs.flatMap(s => flatten(s).map(n => n.tpe.ref() -> n)).toMap
    @tailrec def go(pending: List[String], acc: Reachable): Reachable = pending match {
      case Nil                                         => acc
      case key :: rest if acc.standalone.contains(key) => go(rest, acc)
      case key :: rest =>
        val withFields = nodes.get(key).toList.flatMap { n =>
          if (n.tpe.kind == CppType.Kind.Base) n.variants else n :: Nil
        }
        go(
          withFields.flatMap(_.members.flatMap((_, t) => refs(t))) ::: rest,
          Reachable(acc.standalone + key, acc.fields ++ withFields.map(_.tpe.ref()))
        )
    }
    go(roots.flatMap(r => refs(r.tpe)), Reachable(Set.empty, Set.empty))
  }

  private def fromMsgpackFn(t: CppType)       = t.ref(qualified = false).toLowerCase + "_from_msgpack"
  private def toMsgpackFn(t: CppType)         = t.ref(qualified = false).toLowerCase + "_to_msgpack"
  private def fromMsgpackFieldsFn(t: CppType) = t.ref(qualified = false).toLowerCase + "_fields_from_msgpack"
  private def toMsgpackFieldsFn(t: CppType)   = t.ref(qualified = false).toLowerCase + "_fields_to_msgpack"

  private def isInt32Like(tpe: CppType) =
    tpe.kind == CppType.Kind.StdLib &&
      tpe.namespace.isEmpty &&
      Set("int8_t", "uint16_t", "int16_t", "int32_t").contains(tpe.name)

  private def readValue(tpe: CppType, name: String): List[String] =
    tpe.kind match {
      case CppType.Kind.StdLib =>
        (tpe.namespace ::: tpe.name :: Nil, tpe.ctors) match {
          case ("std" :: "optional" :: Nil, x :: Nil) =>
            s"${tpe.ref()} $name;" ::
              "if(!r_.tryReadNil()) {" ::
              readValue(x, s"${name}_value").map("  " + _) :::
              s"  $name = ${consume(x, s"${name}_value")};" ::
              "}" :: Nil
          case ("std" :: "vector" :: Nil, x :: Nil) =>
            s"${tpe.ref()} $name;" ::
              "{" ::
              s"  const auto ${name}_size = r_.readArrayHeader();" ::
              s"  $name.reserve(${name}_size);" ::
              readArrayElems(x, name, "emplace_back") :::
              "}" :: Nil
          case ("std" :: "set" :: Nil, x :: Nil) =>
            s"${tpe.ref()} $name;" ::
              "{" ::
              s"  const auto ${name}_size = r_.readArrayHeader();" ::
              readArrayElems(x, name, "emplace") :::
              "}" :: Nil
          case ("std" :: "string" :: Nil, Nil) => declare(tpe, name, "r_.readString()") :: Nil
          case ("bool" :: Nil, Nil)            => declare(tpe, name, "r_.readBoolean()") :: Nil
          case ("float" :: Nil, Nil)           => declare(tpe, name, "r_.readFloat32()") :: Nil
          case ("double" :: Nil, Nil)          => declare(tpe, name, "r_.readFloat64()") :: Nil
          case ("int64_t" :: Nil, Nil)         => declare(tpe, name, "r_.readInt64()") :: Nil
          case _ if isInt32Like(tpe) && tpe.name != "int32_t" =>
            declare(tpe, name, s"static_cast<${tpe.ref()}>(r_.readInt32())") :: Nil
          case _ => declare(tpe, name, "r_.readInt32()") :: Nil
        }
      case _ => declare(tpe, name, s"${tpe.ns(fromMsgpackFn(tpe))}(r_)") :: Nil
    }

  private def readArrayElems(x: CppType, name: String, insert: String): List[String] =
    s"  for(size_t ${name}_idx = 0; ${name}_idx < ${name}_size; ++${name}_idx) {" ::
      readValue(x, s"${name}_elem").map("    " + _) :::
      s"    $name.$insert(${consume(x, s"${name}_elem")});" ::
      "  }" :: Nil

  private def writeValue(tpe: CppType, value: String, depth: Int = 0): List[String] =
    tpe.kind match {
      case CppType.Kind.StdLib =>
        (tpe.namespace ::: tpe.name :: Nil, tpe.ctors) match {
          case ("std" :: "optional" :: Nil, x :: Nil) =>
            s"if($value) {" ::
              writeValue(x, s"(*$value)", depth + 1).map("  " + _) :::
              "} else {" ::
              "  w_.writeNil();" ::
              "}" :: Nil
          case ("std" :: ("vector" | "set") :: Nil, x :: Nil) =>
            val elem = s"v${depth}_"
            s"w_.writeArrayHeader($value.size());" ::
              s"for(const auto &$elem : $value) {" ::
              writeValue(x, elem, depth + 1).map("  " + _) :::
              "}" :: Nil
          case ("std" :: "string" :: Nil, Nil) => s"w_.writeString($value);" :: Nil
          case ("bool" :: Nil, Nil)            => s"w_.writeBoolean($value);" :: Nil
          case ("float" :: Nil, Nil)           => s"w_.writeFloat32($value);" :: Nil
          case ("double" :: Nil, Nil)          => s"w_.writeFloat64($value);" :: Nil
          case ("int64_t" :: Nil, Nil)         => s"w_.writeInt64($value);" :: Nil
          case _ if tpe.name == "int32_t"      => s"w_.writeInt32($value);" :: Nil
          case _                               => s"w_.writeInt32(static_cast<int32_t>($value));" :: Nil
        }
      case _ => s"${tpe.ns(toMsgpackFn(tpe))}(w_, $value);" :: Nil
    }

  private def readFieldsBody(s: StructNode, countExpr: String): List[String] =
    s"if($countExpr != ${s.members.size}) throw std::runtime_error(\"Expected ${s.tpe.ref()} with ${s.members.size} field(s)\");" ::
      s.members.flatMap { case (name, tpe) => readValue(tpe, name) } :::
      s"return ${s.ctorInvocation};" :: Nil

  private def writeFieldsBody(s: StructNode): List[String] =
    s.members.flatMap { case (name, tpe) => writeValue(tpe, s"x_.$name") }

  private def msgpackDecls(tpe: CppType): List[String] =
    s"${tpe.ref()} ${fromMsgpackFn(tpe)}(MsgpackReader &);" ::
      s"void ${toMsgpackFn(tpe)}(MsgpackWriter &, const ${tpe.ref()} &);" :: Nil

  def emit(reachable: Reachable)(s: StructNode): List[CppMsgPackCodecGen] = {
    val standalone = reachable.standalone.contains(s.tpe.ref())
    val fields     = reachable.fields.contains(s.tpe.ref())
    val fieldsTo   = fields && (s.members.nonEmpty || standalone)
    val forwardDecls =
      (if (fields) s"${s.tpe.ref()} ${fromMsgpackFieldsFn(s.tpe)}(MsgpackReader &, size_t);" :: Nil else Nil) :::
        (if (fieldsTo) s"void ${toMsgpackFieldsFn(s.tpe)}(MsgpackWriter &, const ${s.tpe.ref()} &);" :: Nil
         else Nil) :::
        (if (standalone) msgpackDecls(s.tpe) else Nil)

    val impls =
      if (s.tpe.kind == CppType.Kind.Base && !standalone) Nil
      else if (s.tpe.kind == CppType.Kind.Base) {
        def returnCase(c: StructNode, i: Int, count: String) =
          s"case $i: return ${c.tpe.ns(fromMsgpackFieldsFn(c.tpe))}(r_, $count);"
        val fromCases = s.variants.zipWithIndex.map { case (c, i) => returnCase(c, i, "n_ - 1") }
        val (nullaryVariants, payloadVariants) = s.variants.zipWithIndex.partition { case (c, _) => c.members.isEmpty }
        val payloadCases =
          if (payloadVariants.isEmpty) Nil
          else
            payloadVariants.map { case (_, i) => s"case $i:" } :::
              "  throw std::runtime_error(\"Expected array payload for non-nullary sum ordinal\");" :: Nil
        val fromNullaryCases = payloadCases ::: nullaryVariants.map { case (c, i) => returnCase(c, i, "0") }
        val toCases = s.variants.zipWithIndex
          .map { case (c, i) =>
            val body =
              if (c.members.isEmpty) s"w_.writeInt32($i);" :: Nil
              else
                s"w_.writeArrayHeader(${c.members.size + 1});" ::
                  s"w_.writeInt32($i);" ::
                  s"${c.tpe.ns(toMsgpackFieldsFn(c.tpe))}(w_, y_);" :: Nil
            s"[&](const ${c.tpe.ref()} &y_) -> void {" :: body.map("  " + _) ::: "}" :: Nil
          }
          .intercalate("," :: Nil)
        "" ::
          s"${s.tpe.ref()} ${fromMsgpackFn(s.tpe)}(MsgpackReader& r_) {" ::
          "  if(r_.nextIsArray()) {" ::
          "    const auto n_ = r_.readArrayHeader();" ::
          "    if(n_ == 0) throw std::runtime_error(\"Expected non-empty sum payload\");" ::
          "    const auto ord_ = r_.readInt32();" ::
          "    switch(ord_) {" ::
          fromCases.map("      " + _) :::
          "      default: throw std::out_of_range(\"Bad ordinal \" + std::to_string(ord_));" ::
          "    }" ::
          "  } else {" ::
          "    const auto ord_ = r_.readInt32();" ::
          "    switch(ord_) {" ::
          fromNullaryCases.map("      " + _) :::
          "      default: throw std::out_of_range(\"Bad ordinal \" + std::to_string(ord_));" ::
          "    }" ::
          "  }" ::
          "}" ::
          "" ::
          s"void ${toMsgpackFn(s.tpe)}(MsgpackWriter& w_, const ${s.tpe.ref()}& x_) {" ::
          "  x_.match_total(" ::
          toCases.map("    " + _) :::
          "  );" ::
          "}" :: Nil
      } else {
        val fieldsFromImpls =
          "" ::
            s"${s.tpe.ref()} ${fromMsgpackFieldsFn(s.tpe)}(MsgpackReader& r_, size_t n_) {" ::
            readFieldsBody(s, "n_").map("  " + _) :::
            "}" :: Nil
        val fieldsToImpls =
          "" ::
            s"void ${toMsgpackFieldsFn(s.tpe)}(MsgpackWriter& w_, const ${s.tpe.ref()}& x_) {" ::
            writeFieldsBody(s).map("  " + _) :::
            "}" :: Nil
        val standaloneImpls =
          "" ::
            s"${s.tpe.ref()} ${fromMsgpackFn(s.tpe)}(MsgpackReader& r_) {" ::
            "  const auto n_ = r_.readArrayHeader();" ::
            s"  return ${s.tpe.ns(fromMsgpackFieldsFn(s.tpe))}(r_, n_);" ::
            "}" ::
            "" ::
            s"void ${toMsgpackFn(s.tpe)}(MsgpackWriter& w_, const ${s.tpe.ref()}& x_) {" ::
            s"  w_.writeArrayHeader(${s.members.size});" ::
            s"  ${s.tpe.ns(toMsgpackFieldsFn(s.tpe))}(w_, x_);" ::
            "}" :: Nil
        (if (fields) fieldsFromImpls else Nil) ::: (if (fieldsTo) fieldsToImpls else Nil) :::
          (if (standalone) standaloneImpls else Nil)
      }

    s.variants.flatMap(emit(reachable)(_)) :+ CppMsgPackCodecGen(s.tpe.namespace, forwardDecls, impls)
  }

  def rootDecls(root: Root): List[String] = {
    val tpe = root.tpe.ref()
    s"[[nodiscard]] POLYREGION_EXPORT std::vector<uint8_t> ${root.stem}_to_msgpack(const $tpe&);" ::
      s"[[nodiscard]] POLYREGION_EXPORT $tpe ${root.stem}_from_msgpack(const uint8_t*, const uint8_t*);" ::
      s"[[nodiscard]] POLYREGION_EXPORT $tpe ${root.stem}_from_msgpack(const std::vector<uint8_t>&);" :: Nil
  }

  def rootImpl(root: Root): List[String] = {
    val tpe = root.tpe.ref()
    val formatWrite = root.format match {
      case WireFormat.Raw => Nil
      case WireFormat.Versioned(schema, _) =>
        "w_.writeArrayHeader(2);" :: s"w_.writeString(std::string(${schema.hash}));" :: Nil
    }
    val formatRead = root.format match {
      case WireFormat.Raw => Nil
      case WireFormat.Versioned(schema, payloadLabel) =>
        val hash      = schema.hash
        val hashLabel = schema.label
        "const auto n_ = r_.readArrayHeader();" ::
          s"if(n_ != 2) throw std::runtime_error(\"Expected versioned $payloadLabel array of size 2\");" ::
          "const auto hash_ = r_.readString();" ::
          s"if(hash_ != $hash) throw std::runtime_error(\"Expecting $hashLabel hash to be \" + std::string($hash) + \", but was \" + hash_);" :: Nil
    }
    "" ::
      s"std::vector<uint8_t> ${root.stem}_to_msgpack(const $tpe& x_) {" ::
      "  return encodeInterned([&](MsgpackWriter& w_) {" ::
      (formatWrite ::: writeValue(root.tpe, "x_")).map("    " + _) :::
      "  });" ::
      "}" ::
      "" ::
      s"$tpe ${root.stem}_from_msgpack(const uint8_t* begin_, const uint8_t* end_) {" ::
      "  return decodeMaybeInterned(begin_, end_, [](MsgpackReader& r_) {" ::
      (formatRead ::: readValue(root.tpe, "value_") ::: "return value_;" :: Nil).map("    " + _) :::
      "  });" ::
      "}" ::
      "" ::
      s"$tpe ${root.stem}_from_msgpack(const std::vector<uint8_t>& xs_) {" ::
      s"  return ${root.stem}_from_msgpack(xs_.data(), xs_.data() + xs_.size());" ::
      "}" :: Nil
  }
}

private case class CppMsgPackCodecGen(
    namespace: List[String],
    forwardDecls: List[String],
    impls: List[String]
)
