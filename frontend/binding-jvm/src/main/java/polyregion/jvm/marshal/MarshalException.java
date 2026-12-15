package polyregion.jvm.marshal;

import polyregion.jvm.runtime.PolyregionRuntimeException;

public class MarshalException extends PolyregionRuntimeException {
  private static final long serialVersionUID = 1L;

  public MarshalException(String message) {
    super(message);
  }

  public MarshalException(String message, Throwable cause) {
    super(message, cause);
  }
}
