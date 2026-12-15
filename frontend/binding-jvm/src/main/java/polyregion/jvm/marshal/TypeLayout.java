package polyregion.jvm.marshal;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

public final class TypeLayout {

  public enum Kind {
    PRIM('p'),
    STRUCT('s'),
    ARRAY('a');

    final char code;

    Kind(char code) {
      this.code = code;
    }

    static Kind of(char code) {
      for (Kind k : values()) if (k.code == code) return k;
      throw new MarshalException("Unknown layout member kind `" + code + "`");
    }
  }

  public static final class Field {
    public final String name;

    public final String descriptor;

    public final Kind kind;
    public final int offset;
    public final int size;

    public final String element;

    public final boolean readOnly;

    public final boolean readbackWritable;

    public final int ptrDepth;

    public Field(String name, String descriptor, Kind kind, int offset, int size, String element) {
      this(name, descriptor, kind, offset, size, element, false, false, 0);
    }

    public Field(
        String name,
        String descriptor,
        Kind kind,
        int offset,
        int size,
        String element,
        boolean readOnly) {
      this(name, descriptor, kind, offset, size, element, readOnly, false, 0);
    }

    public Field(
        String name,
        String descriptor,
        Kind kind,
        int offset,
        int size,
        String element,
        boolean readOnly,
        boolean readbackWritable,
        int ptrDepth) {
      this.name = Objects.requireNonNull(name);
      this.descriptor = Objects.requireNonNull(descriptor);
      this.kind = Objects.requireNonNull(kind);
      this.offset = offset;
      this.size = size;
      this.element = Objects.requireNonNull(element);
      this.readOnly = readOnly;
      this.readbackWritable = readbackWritable;
      this.ptrDepth = ptrDepth;
    }

    @Override
    public String toString() {
      return name + "@" + offset + ":" + size + " " + kind + " " + descriptor;
    }
  }

  public final String name;

  public final String className;

  public final int size;
  public final int alignment;

  // -1 when the class takes no part in dispatch
  public final int tagOffset;

  public final int tag;

  public final Field[] fields;

  public final boolean needsCells;

  public TypeLayout(
      String name,
      String className,
      int size,
      int alignment,
      int tagOffset,
      int tag,
      Field[] fields) {
    this(name, className, size, alignment, tagOffset, tag, fields, false);
  }

  public TypeLayout(
      String name,
      String className,
      int size,
      int alignment,
      int tagOffset,
      int tag,
      Field[] fields,
      boolean needsCells) {
    this.name = Objects.requireNonNull(name);
    this.className = Objects.requireNonNull(className);
    this.size = size;
    this.alignment = alignment;
    this.tagOffset = tagOffset;
    this.tag = tag;
    this.fields = fields.clone();
    this.needsCells = needsCells;
  }

  public Field field(String name) {
    for (Field f : fields) if (f.name.equals(name)) return f;
    throw new MarshalException("TypeLayout " + this.name + " has no field `" + name + "`");
  }

  public Optional<Field[]> sequenceFields() {
    Field length = null, data = null;
    for (Field f : fields) {
      if (f.name.equals("length_")) length = f;
      if (f.name.equals("data")) data = f;
    }
    return length != null && data != null
        ? Optional.of(new Field[] {length, data})
        : Optional.empty();
  }

  @Override
  public String toString() {
    return "TypeLayout{"
        + name
        + ", size="
        + size
        + ", fields="
        + java.util.Arrays.toString(fields)
        + "}";
  }

  private static final String VERSION = "TL4";

  private static String escape(String s) {
    StringBuilder b = new StringBuilder(s.length());
    for (int i = 0; i < s.length(); i++) {
      char c = s.charAt(i);
      if (c == '%' || c == '~' || c == ':' || c == ',' || c == '@' || c == ';' || c == '|' || c < 33
          || c > 126) b.append('%').append(String.format("%04x", (int) c));
      else b.append(c);
    }
    return b.toString();
  }

  private static String unescape(String s) {
    if (s.indexOf('%') < 0) return s;
    StringBuilder b = new StringBuilder(s.length());
    for (int i = 0; i < s.length(); i++) {
      char c = s.charAt(i);
      if (c == '%') {
        if (i + 5 > s.length()) throw new MarshalException("Truncated escape in `" + s + "`");
        b.append((char) parseInt(s.substring(i + 1, i + 5), 16));
        i += 4;
      } else b.append(c);
    }
    return b.toString();
  }

  private static int parseInt(String text, int radix) {
    try {
      return Integer.parseInt(text, radix);
    } catch (NumberFormatException e) {
      throw new MarshalException("Malformed number `" + text + "` in a layout", e);
    }
  }

  // name:className:size:alignment:tagOffset:tag:cells:member,member,...
  // member = name@offset:size:kind:descriptor:element:flags, flags: r read-only, w copied through
  // on read-back
  public String encode() {
    StringBuilder b = new StringBuilder();
    b.append(escape(name)).append(':').append(escape(className)).append(':');
    b.append(size).append(':').append(alignment).append(':');
    b.append(tagOffset)
        .append(':')
        .append(tag)
        .append(':')
        .append(needsCells ? "c" : "")
        .append(':');
    for (int i = 0; i < fields.length; i++) {
      Field f = fields[i];
      if (i > 0) b.append(',');
      b.append(escape(f.name)).append('@').append(f.offset).append(':').append(f.size).append(':');
      b.append(f.kind.code)
          .append(':')
          .append(escape(f.descriptor))
          .append(':')
          .append(escape(f.element));
      b.append(':')
          .append(f.readOnly ? "r" : "")
          .append(f.readbackWritable ? "w" : "")
          .append(':')
          .append(f.ptrDepth);
    }
    return b.toString();
  }

  // TL4~layout~layout...
  public static String encodeAll(Iterable<TypeLayout> layouts) {
    StringBuilder b = new StringBuilder(VERSION);
    for (TypeLayout l : layouts) b.append('~').append(l.encode());
    return b.toString();
  }

  public static TypeLayout decode(String text) {
    String[] head = text.split(":", 8);
    if (head.length != 8) throw new MarshalException("Malformed layout `" + text + "`");
    List<Field> fields = new ArrayList<>();
    if (!head[7].isEmpty())
      for (String member : head[7].split(",")) {
        int at = member.indexOf('@');
        if (at < 0) throw new MarshalException("Malformed layout member `" + member + "`");
        String[] rest = member.substring(at + 1).split(":", 7);
        if (rest.length != 7 || rest[2].length() != 1)
          throw new MarshalException("Malformed layout member `" + member + "`");
        fields.add(
            new Field(
                unescape(member.substring(0, at)),
                unescape(rest[3]),
                Kind.of(rest[2].charAt(0)),
                parseInt(rest[0], 10),
                parseInt(rest[1], 10),
                unescape(rest[4]),
                rest[5].indexOf('r') >= 0,
                rest[5].indexOf('w') >= 0,
                parseInt(rest[6], 10)));
      }
    return new TypeLayout(
        unescape(head[0]),
        unescape(head[1]),
        parseInt(head[2], 10),
        parseInt(head[3], 10),
        parseInt(head[4], 10),
        parseInt(head[5], 10),
        fields.toArray(new Field[0]),
        head[6].equals("c"));
  }

  public static Map<String, TypeLayout> decodeAll(String text) {
    String[] parts = text.split("~", -1);
    if (!parts[0].equals(VERSION))
      throw new MarshalException(
          "Unsupported layout encoding `" + parts[0] + "`, expected " + VERSION);
    Map<String, TypeLayout> out = new LinkedHashMap<>();
    for (int i = 1; i < parts.length; i++) {
      if (parts[i].isEmpty()) continue;
      TypeLayout l = decode(parts[i]);
      if (out.put(l.name, l) != null)
        throw new MarshalException("Duplicate layout name `" + l.name + "`");
    }
    return out;
  }
}
