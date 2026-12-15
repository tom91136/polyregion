package polyregion.javalang;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import polyregion.jvm.Prim;

public final class LaunchDescriptor {

  public static final class Source {

    enum Form {
      SCALAR('\0'),
      REFERENCE('a'),
      LENGTH('l'),
      ROW_LENGTHS('R'),
      STATIC('s'),
      RESULT('r');

      final char code;

      Form(char code) {
        this.code = code;
      }
    }

    final Form form;
    final Prim prim;
    final int capture;
    final String staticField;

    private Source(Form form, Prim prim, int capture, String staticField) {
      this.form = form;
      this.prim = prim;
      this.capture = capture;
      this.staticField = staticField;
    }

    public static Source scalar(Prim prim, int capture) {
      return new Source(Form.SCALAR, prim, capture, "");
    }

    public static Source reference(int capture) {
      return new Source(Form.REFERENCE, null, capture, "");
    }

    public static Source length(int capture) {
      return new Source(Form.LENGTH, null, capture, "");
    }

    public static Source rowLengths(int capture) {
      return new Source(Form.ROW_LENGTHS, null, capture, "");
    }

    public static Source staticField(String name) {
      return new Source(Form.STATIC, null, 0, name);
    }

    public static Source result() {
      return new Source(Form.RESULT, null, 0, "");
    }

    String encode() {
      switch (form) {
        case SCALAR:
          return "" + prim.code + capture;
        case STATIC:
          return form.code + staticField;
        case RESULT:
          return "" + form.code;
        default:
          return "" + form.code + capture;
      }
    }

    @Override
    public String toString() {
      return encode();
    }

    static Source decode(String text) {
      char code = text.charAt(0);
      String rest = text.substring(1);
      switch (code) {
        case 'a':
          return reference(Integer.parseInt(rest));
        case 'l':
          return length(Integer.parseInt(rest));
        case 'R':
          return rowLengths(Integer.parseInt(rest));
        case 's':
          return staticField(rest);
        case 'r':
          return result();
        default:
          return scalar(Prim.of(code), Integer.parseInt(rest));
      }
    }
  }

  public static final class EnvironmentField {
    final int offset;
    final Source source;

    public EnvironmentField(int offset, Source source) {
      this.offset = offset;
      this.source = Objects.requireNonNull(source);
    }
  }

  public static final class Argument {

    enum Form {
      SCALAR('P'),
      ARRAY('A'),
      LITERAL('L'),
      CALLABLE('C');

      final char code;

      Form(char code) {
        this.code = code;
      }
    }

    final Form form;
    final Prim prim;
    final long literal;
    final int environmentSize;
    final List<EnvironmentField> environment;

    private Argument(
        Form form,
        Prim prim,
        long literal,
        int environmentSize,
        List<EnvironmentField> environment) {
      this.form = form;
      this.prim = prim;
      this.literal = literal;
      this.environmentSize = environmentSize;
      this.environment = environment;
    }

    public static Argument scalar(Prim prim) {
      return new Argument(Form.SCALAR, prim, 0, 0, Collections.<EnvironmentField>emptyList());
    }

    public static Argument array(Prim element) {
      return new Argument(Form.ARRAY, element, 0, 0, Collections.<EnvironmentField>emptyList());
    }

    public static Argument literal(long value) {
      return new Argument(
          Form.LITERAL, Prim.LONG, value, 0, Collections.<EnvironmentField>emptyList());
    }

    public static Argument callable(int size, List<EnvironmentField> environment) {
      return new Argument(Form.CALLABLE, null, 0, size, environment);
    }

    String encode() {
      switch (form) {
        case LITERAL:
          return "" + form.code + literal;
        case CALLABLE:
          List<String> fields = new ArrayList<>();
          for (EnvironmentField f : environment) fields.add(f.offset + f.source.encode());
          return "" + form.code + environmentSize + ":" + String.join(",", fields);
        default:
          return "" + form.code + prim.code;
      }
    }

    @Override
    public String toString() {
      return encode();
    }

    static Argument decode(String text) {
      String rest = text.substring(1);
      switch (text.charAt(0)) {
        case 'P':
          return scalar(Prim.of(rest.charAt(0)));
        case 'A':
          return array(Prim.of(rest.charAt(0)));
        case 'L':
          return literal(Long.parseLong(rest));
        case 'C':
          int colon = rest.indexOf(':');
          List<EnvironmentField> fields = new ArrayList<>();
          for (String field : split(rest.substring(colon + 1), ",")) {
            int digits = 0;
            while (Character.isDigit(field.charAt(digits))) digits++;
            fields.add(
                new EnvironmentField(
                    Integer.parseInt(field.substring(0, digits)),
                    Source.decode(field.substring(digits))));
          }
          return callable(Integer.parseInt(rest.substring(0, colon)), fields);
        default:
          throw new IllegalArgumentException("Unknown launch argument `" + text + "`");
      }
    }
  }

  private static final char UNSUPPORTED = '!';
  private static final char NO_RESULT = 'V';
  private static final int REASON_LIMIT = 4000;

  final String unsupported;

  final String entry;
  final List<Argument> arguments;

  final Prim result;

  final Prim regionResult;

  final String layouts;

  final List<String> codecs;

  private LaunchDescriptor(
      String unsupported,
      String entry,
      List<Argument> arguments,
      Prim result,
      Prim regionResult,
      String layouts,
      List<String> codecs) {
    this.unsupported = unsupported;
    this.entry = entry;
    this.arguments = arguments;
    this.result = result;
    this.regionResult = regionResult;
    this.layouts = layouts;
    this.codecs = codecs;
  }

  public LaunchDescriptor(
      String entry,
      List<Argument> arguments,
      Prim result,
      Prim regionResult,
      String layouts,
      List<String> codecs) {
    this(null, Objects.requireNonNull(entry), arguments, result, regionResult, layouts, codecs);
  }

  // throws when called, so that one unsupported call does not stop the build
  public static LaunchDescriptor unsupported(String reason) {
    return new LaunchDescriptor(
        reason.substring(0, Math.min(reason.length(), REASON_LIMIT)),
        "",
        Collections.<Argument>emptyList(),
        null,
        null,
        "",
        Collections.<String>emptyList());
  }

  // entry|result|argument;argument|regionResult|layouts|codec,codec, or !reason
  public String encode() {
    if (unsupported != null) return UNSUPPORTED + unsupported;
    List<String> encoded = new ArrayList<>();
    for (Argument argument : arguments) encoded.add(argument.encode());
    return String.join(
        "|",
        entry,
        String.valueOf(codeOf(result)),
        String.join(";", encoded),
        String.valueOf(codeOf(regionResult)),
        layouts,
        String.join(",", codecs));
  }

  public static LaunchDescriptor decode(String text) {
    if (!text.isEmpty() && text.charAt(0) == UNSUPPORTED) return unsupported(text.substring(1));
    String[] parts = text.split("\\|", 6);
    if (parts.length != 6)
      throw new IllegalArgumentException("Malformed launch descriptor `" + text + "`");
    List<Argument> arguments = new ArrayList<>();
    for (String argument : split(parts[2], ";")) arguments.add(Argument.decode(argument));
    return new LaunchDescriptor(
        parts[0], arguments, primOf(parts[1]), primOf(parts[3]), parts[4], split(parts[5], ","));
  }

  private static char codeOf(Prim prim) {
    return prim == null ? NO_RESULT : prim.code;
  }

  private static Prim primOf(String text) {
    return text.charAt(0) == NO_RESULT ? null : Prim.of(text.charAt(0));
  }

  private static List<String> split(String text, String separator) {
    return text.isEmpty()
        ? Collections.<String>emptyList()
        : java.util.Arrays.asList(text.split(separator));
  }
}
