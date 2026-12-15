package polyregion.jvm.compiler;

import java.util.Arrays;
import java.util.Objects;

@SuppressWarnings("unused")
public final class Compilation {

  public final byte[] program;
  public final String[] features;
  public final String[] entryArgs;
  public final Event[] events;
  public final StructLayout[] layouts;
  public final String messages;
  public final String[] scratch;

  Compilation(
      byte[] program,
      String[] features,
      String[] entryArgs,
      Event[] events,
      StructLayout[] layouts,
      String messages,
      String[] scratch) {
    this.program = Objects.requireNonNull(program);
    this.features = Objects.requireNonNull(features);
    this.entryArgs = Objects.requireNonNull(entryArgs);
    this.events = Objects.requireNonNull(events);
    this.layouts = Objects.requireNonNull(layouts);
    this.messages = Objects.requireNonNull(messages);
    this.scratch = Objects.requireNonNull(scratch);
  }

  @Override
  public String toString() {
    return "Compilation{"
        + "program="
        + (program.length / 1000)
        + "KB"
        + ", features="
        + Arrays.toString(features)
        + ", entryArgs="
        + Arrays.toString(entryArgs)
        + ", events="
        + Arrays.toString(events)
        + ", layouts="
        + Arrays.toString(layouts)
        + ", messages='"
        + messages
        + "'"
        + '}';
  }
}
