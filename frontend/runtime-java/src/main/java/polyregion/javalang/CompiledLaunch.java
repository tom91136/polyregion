package polyregion.javalang;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.List;
import polyregion.jvm.Prim;
import polyregion.jvm.runtime.ReflectedArray;

public abstract class CompiledLaunch {

  public static final String PACKAGE = "polyregion.$gen$";

  public abstract String descriptor();

  public abstract byte[] binary();

  public static String nameOf(String identity, List<String> parts) {
    String raw = identity + "|" + String.join(",", parts);
    StringBuilder name = new StringBuilder("Launch$");
    for (char c : identity.toCharArray()) name.append(Character.isLetterOrDigit(c) ? c : '_');
    byte[] digest = messageDigest("SHA-1").digest(raw.getBytes(StandardCharsets.UTF_8));
    name.append('$').append(hex(digest, 8));
    return PACKAGE + "." + name;
  }

  static MessageDigest messageDigest(String algorithm) {
    try {
      return MessageDigest.getInstance(algorithm);
    } catch (NoSuchAlgorithmException e) {
      throw new AssertionError(e);
    }
  }

  static String hex(byte[] bytes, int limit) {
    char[] digits = "0123456789abcdef".toCharArray();
    StringBuilder out = new StringBuilder();
    for (int i = 0; i < limit; i++)
      out.append(digits[(bytes[i] >> 4) & 0xf]).append(digits[bytes[i] & 0xf]);
    return out.toString();
  }

  public static String codeOf(Object arg) {
    if (arg instanceof ReflectedArray) return "[" + ((ReflectedArray) arg).elementCode();
    return codeOf(arg.getClass());
  }

  public static String codeOf(Class<?> cls) {
    Prim prim = cls.isPrimitive() ? Prim.of(cls) : Prim.ofBoxed(cls);
    if (prim != null) return String.valueOf(prim.code);
    if (cls.isArray() && cls.getComponentType().isPrimitive())
      return "[" + codeOf(cls.getComponentType());
    return "";
  }
}
