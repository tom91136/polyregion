package polyregion.jvm.runtime;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.function.Supplier;
import polyregion.jvm.compiler.Target;

public class LaunchBundle {

  private final String program;
  private final Supplier<byte[]> hostObject;
  private final Supplier<ModuleImage[]> modules;
  private final boolean hostOnly;

  public LaunchBundle(
      String program,
      Supplier<byte[]> hostObject,
      Supplier<ModuleImage[]> modules,
      boolean hostOnly) {
    this.program = Objects.requireNonNull(program);
    this.hostObject = Objects.requireNonNull(hostObject);
    this.modules = Objects.requireNonNull(modules);
    this.hostOnly = hostOnly;
  }

  public static LaunchBundle of(String program, byte[] hostObject, ModuleImage[] modules) {
    return new LaunchBundle(program, () -> hostObject, () -> modules, modules.length == 0);
  }

  public static byte[] encodeAll(List<LaunchBundle> bundles) {
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    try (DataOutputStream out = new DataOutputStream(bytes)) {
      out.writeInt(bundles.size());
      for (LaunchBundle bundle : bundles) {
        out.writeUTF(bundle.program);
        writeBytes(out, bundle.hostObject.get());
        ModuleImage[] modules = bundle.modules.get();
        out.writeInt(modules.length);
        for (ModuleImage module : modules) {
          out.writeUTF(module.name);
          out.writeByte(module.target.value());
          out.writeInt(module.features.length);
          for (String feature : module.features) out.writeUTF(feature);
          writeBytes(out, module.image);
        }
      }
    } catch (IOException e) {
      throw new IllegalStateException("Cannot encode launch bundles", e);
    }
    return bytes.toByteArray();
  }

  public static LaunchBundle[] decodeAll(byte[] bytes) {
    try (DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes))) {
      LaunchBundle[] bundles = new LaunchBundle[in.readInt()];
      for (int b = 0; b < bundles.length; b++) {
        String program = in.readUTF();
        byte[] hostObject = readBytes(in);
        ModuleImage[] modules = new ModuleImage[in.readInt()];
        for (int m = 0; m < modules.length; m++) {
          String name = in.readUTF();
          Target target = Target.of(in.readByte());
          String[] features = new String[in.readInt()];
          for (int f = 0; f < features.length; f++) features[f] = in.readUTF();
          modules[m] = new ModuleImage(name, target, features, readBytes(in));
        }
        bundles[b] = of(program, hostObject, modules);
      }
      return bundles;
    } catch (IOException e) {
      throw new IllegalStateException("Malformed launch bundles", e);
    }
  }

  private static void writeBytes(DataOutputStream out, byte[] bytes) throws IOException {
    out.writeInt(bytes.length);
    out.write(bytes);
  }

  private static byte[] readBytes(DataInputStream in) throws IOException {
    byte[] bytes = new byte[in.readInt()];
    in.readFully(bytes);
    return bytes;
  }

  public String program() {
    return program;
  }

  public boolean hostOnly() {
    return hostOnly;
  }

  public LoadOutcome refusal(Context context) {
    if (hostOnly) return null;
    int found = context.select(modules.get());
    return found >= 0 ? null : LoadOutcome.of((byte) -found);
  }

  public void load() {
    HostPrograms.ensureLoaded(
        program,
        () -> Context.hostProgramLoaded(program),
        () -> Context.loadHostProgram(program, hostObject.get()));
  }

  public void call(Context context, String entry, byte[] types, byte[] data) {
    context.callHost(modules.get(), program, entry, types, data);
  }

  public static LaunchBundle select(String entry, LaunchBundle[] bundles, Context context) {
    LaunchBundle chosen = null;
    List<LoadOutcome> refusals = new ArrayList<>();
    for (LaunchBundle bundle : bundles) {
      if (bundle.hostOnly()) {
        if (chosen == null) chosen = bundle;
      } else {
        LoadOutcome refusal = bundle.refusal(context);
        if (refusal == null) return bundle;
        refusals.add(refusal);
      }
    }
    if (chosen == null)
      throw refusal("No compiled variant of `" + entry + "` accepts " + context, refusals);
    return chosen;
  }

  public static PolyregionRuntimeException refusal(String message, Iterable<LoadOutcome> outcomes) {
    LoadOutcome worst = null;
    for (LoadOutcome outcome : outcomes)
      if (worst == null || outcome.value() > worst.value()) worst = outcome;
    return worst == LoadOutcome.LACKS
        ? new CapabilityGapException(message)
        : new PolyregionRuntimeException(message);
  }

  public static PolyregionRuntimeException refusal(String message, int selected) {
    return refusal(message, Collections.singletonList(LoadOutcome.of((byte) -selected)));
  }
}
