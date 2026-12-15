package polyregion.precompiled;

import java.io.InputStream;

// proves that the runtime reads class bytes without loading
public final class HiddenResourceLoader extends ClassLoader {

  public HiddenResourceLoader(ClassLoader parent) {
    super(parent);
  }

  @Override
  public InputStream getResourceAsStream(String name) {
    return null;
  }
}
