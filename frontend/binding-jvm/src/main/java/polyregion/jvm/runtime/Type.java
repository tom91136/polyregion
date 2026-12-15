// AUTO-GENERATED from PolyAST.Enums via polyregion.ast.CodeGen. DO NOT EDIT.
package polyregion.jvm.runtime;

import polyregion.jvm.ByteEnum;

@SuppressWarnings("unused")
public enum Type implements ByteEnum {
  VOID((byte) 1, 0),
  BOOL((byte) 2, 1),
  CHAR((byte) 4, 2),
  BYTE((byte) 7, 1),
  SHORT((byte) 8, 2),
  INT((byte) 9, 4),
  LONG((byte) 10, 8),
  FLOAT((byte) 12, 4),
  DOUBLE((byte) 13, 8),
  PTR((byte) 14, 8);

  public static final Type[] VALUES = values();

  final byte value;
  final int sizeInBytes;

  Type(byte value, int sizeInBytes) {
    this.value = value;
    this.sizeInBytes = sizeInBytes;
  }

  @Override
  public byte value() {
    return value;
  }

  public int sizeInBytes() {
    return sizeInBytes;
  }

  public static Type of(byte value) {
    for (Type v : VALUES) if (v.value == value) return v;
    throw new IllegalArgumentException("Unknown Type value " + value);
  }
}
