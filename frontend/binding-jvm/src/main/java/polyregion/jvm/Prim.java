package polyregion.jvm;

import java.nio.ByteBuffer;

public enum Prim {
  BOOL('Z', boolean.class, Boolean.class, 1) {
    public Object get(ByteBuffer b, int at) {
      return b.get(at) != 0;
    }

    public void put(ByteBuffer b, int at, Object v) {
      b.put(at, (byte) ((Boolean) v ? 1 : 0));
    }

    public void writeArray(Object xs, ByteBuffer b) {
      boolean[] a = (boolean[]) xs;
      for (int i = 0; i < a.length; i++) b.put(i, (byte) (a[i] ? 1 : 0));
    }

    public void readArray(ByteBuffer b, Object xs) {
      boolean[] a = (boolean[]) xs;
      for (int i = 0; i < a.length; i++) a[i] = b.get(i) != 0;
    }
  },
  BYTE('B', byte.class, Byte.class, 1) {
    public Object get(ByteBuffer b, int at) {
      return b.get(at);
    }

    public void put(ByteBuffer b, int at, Object v) {
      b.put(at, (Byte) v);
    }

    public void writeArray(Object xs, ByteBuffer b) {
      b.duplicate().put((byte[]) xs);
    }

    public void readArray(ByteBuffer b, Object xs) {
      b.duplicate().get((byte[]) xs);
    }
  },
  CHAR('C', char.class, Character.class, 2) {
    public Object get(ByteBuffer b, int at) {
      return b.getChar(at);
    }

    public void put(ByteBuffer b, int at, Object v) {
      b.putChar(at, (Character) v);
    }

    public void writeArray(Object xs, ByteBuffer b) {
      b.asCharBuffer().put((char[]) xs);
    }

    public void readArray(ByteBuffer b, Object xs) {
      b.asCharBuffer().get((char[]) xs);
    }
  },
  SHORT('S', short.class, Short.class, 2) {
    public Object get(ByteBuffer b, int at) {
      return b.getShort(at);
    }

    public void put(ByteBuffer b, int at, Object v) {
      b.putShort(at, (Short) v);
    }

    public void writeArray(Object xs, ByteBuffer b) {
      b.asShortBuffer().put((short[]) xs);
    }

    public void readArray(ByteBuffer b, Object xs) {
      b.asShortBuffer().get((short[]) xs);
    }
  },
  INT('I', int.class, Integer.class, 4) {
    public Object get(ByteBuffer b, int at) {
      return b.getInt(at);
    }

    public void put(ByteBuffer b, int at, Object v) {
      b.putInt(at, (Integer) v);
    }

    public void writeArray(Object xs, ByteBuffer b) {
      b.asIntBuffer().put((int[]) xs);
    }

    public void readArray(ByteBuffer b, Object xs) {
      b.asIntBuffer().get((int[]) xs);
    }
  },
  LONG('J', long.class, Long.class, 8) {
    public Object get(ByteBuffer b, int at) {
      return b.getLong(at);
    }

    public void put(ByteBuffer b, int at, Object v) {
      b.putLong(at, (Long) v);
    }

    public void writeArray(Object xs, ByteBuffer b) {
      b.asLongBuffer().put((long[]) xs);
    }

    public void readArray(ByteBuffer b, Object xs) {
      b.asLongBuffer().get((long[]) xs);
    }
  },
  FLOAT('F', float.class, Float.class, 4) {
    public Object get(ByteBuffer b, int at) {
      return b.getFloat(at);
    }

    public void put(ByteBuffer b, int at, Object v) {
      b.putFloat(at, (Float) v);
    }

    public void writeArray(Object xs, ByteBuffer b) {
      b.asFloatBuffer().put((float[]) xs);
    }

    public void readArray(ByteBuffer b, Object xs) {
      b.asFloatBuffer().get((float[]) xs);
    }
  },
  DOUBLE('D', double.class, Double.class, 8) {
    public Object get(ByteBuffer b, int at) {
      return b.getDouble(at);
    }

    public void put(ByteBuffer b, int at, Object v) {
      b.putDouble(at, (Double) v);
    }

    public void writeArray(Object xs, ByteBuffer b) {
      b.asDoubleBuffer().put((double[]) xs);
    }

    public void readArray(ByteBuffer b, Object xs) {
      b.asDoubleBuffer().get((double[]) xs);
    }
  };

  public final char code;
  public final Class<?> type;
  public final Class<?> boxed;
  public final int size;

  Prim(char code, Class<?> type, Class<?> boxed, int size) {
    this.code = code;
    this.type = type;
    this.boxed = boxed;
    this.size = size;
  }

  public abstract Object get(ByteBuffer b, int at);

  public abstract void put(ByteBuffer b, int at, Object v);

  public abstract void writeArray(Object xs, ByteBuffer b);

  public abstract void readArray(ByteBuffer b, Object xs);

  public static Prim of(Class<?> type) {
    for (Prim p : values()) if (p.type == type) return p;
    return null;
  }

  public static Prim ofBoxed(Class<?> type) {
    for (Prim p : values()) if (p.boxed == type) return p;
    return null;
  }

  public static Prim of(char code) {
    for (Prim p : values()) if (p.code == code) return p;
    throw new IllegalArgumentException("Unknown primitive code `" + code + "`");
  }
}
