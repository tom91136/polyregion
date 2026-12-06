package polyregion.javalang;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.List;

public abstract class LaunchSite {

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
    for (int i = 0; i < limit; i++) out.append(digits[(bytes[i] >> 4) & 0xf]).append(digits[bytes[i] & 0xf]);
    return out.toString();
  }

  public static String codeOf(Object arg) {
    if (arg instanceof polyregion.jvm.runtime.ReflectedArray)
      return "[" + ((polyregion.jvm.runtime.ReflectedArray) arg).elementCode();
    return codeOf(arg.getClass());
  }

  public static String codeOf(Class<?> cls) {
    if (cls == Integer.class || cls == int.class) return "I";
    if (cls == Long.class || cls == long.class) return "J";
    if (cls == Float.class || cls == float.class) return "F";
    if (cls == Double.class || cls == double.class) return "D";
    if (cls == Short.class || cls == short.class) return "S";
    if (cls == Byte.class || cls == byte.class) return "B";
    if (cls == Character.class || cls == char.class) return "C";
    if (cls == Boolean.class || cls == boolean.class) return "Z";
    if (cls.isArray() && cls.getComponentType().isPrimitive())
      return "[" + codeOf(cls.getComponentType());
    return "";
  }
}
