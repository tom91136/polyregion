package polyregion.precompiled;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.jar.JarEntry;
import java.util.jar.JarOutputStream;
import java.util.stream.Stream;

public final class Jars {

  private Jars() {}

  public static void pack(Path classes, Path jar) throws IOException {
    try (JarOutputStream out = new JarOutputStream(Files.newOutputStream(jar));
        Stream<Path> paths = Files.walk(classes)) {
      paths
          .filter(Files::isRegularFile)
          .forEach(
              p -> {
                String entry = classes.relativize(p).toString().replace('\\', '/');
                try {
                  out.putNextEntry(new JarEntry(entry));
                  Files.copy(p, out);
                  out.closeEntry();
                } catch (IOException e) {
                  throw new UncheckedIOException(e);
                }
              });
    }
  }
}
