package polyregion.jvm;

import java.util.Base64;

public final class Binary {
  public static final int CHUNK_SIZE = 30000;

  private Binary() {}

  public static String[] encode(byte[] bytes) {
    String encoded = Base64.getEncoder().encodeToString(bytes);
    int count = (encoded.length() + CHUNK_SIZE - 1) / CHUNK_SIZE;
    String[] chunks = new String[count];
    for (int i = 0; i < count; i++)
      chunks[i] =
          encoded.substring(i * CHUNK_SIZE, Math.min((i + 1) * CHUNK_SIZE, encoded.length()));
    return chunks;
  }

  public static byte[] decode(String[] chunks) {
    StringBuilder encoded = new StringBuilder();
    for (String chunk : chunks) encoded.append(chunk);
    return Base64.getDecoder().decode(encoded.toString());
  }
}
