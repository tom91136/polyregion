package polyregion.javalang;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.util.Arrays;
import java.util.Collections;
import org.junit.Test;
import polyregion.jvm.runtime.CapabilityGapException;
import polyregion.jvm.runtime.LaunchBundle;
import polyregion.jvm.runtime.LoadOutcome;

public class LaunchRefusalTest {

  @Test
  public void lacksOnlyIsACapabilityGap() {
    assertTrue(
        LaunchBundle.refusal("refused", Collections.singletonList(LoadOutcome.LACKS))
            instanceof CapabilityGapException);
  }

  @Test
  public void formatAndLacksIsACapabilityGap() {
    assertTrue(
        LaunchBundle.refusal("refused", Arrays.asList(LoadOutcome.FORMAT, LoadOutcome.LACKS))
            instanceof CapabilityGapException);
  }

  @Test
  public void formatAloneIsPlain() {
    assertFalse(
        LaunchBundle.refusal("refused", Collections.singletonList(LoadOutcome.FORMAT))
            instanceof CapabilityGapException);
  }

  @Test
  public void lacksAndUnpreparedIsPlain() {
    assertFalse(
        LaunchBundle.refusal("refused", Arrays.asList(LoadOutcome.LACKS, LoadOutcome.UNPREPARED))
            instanceof CapabilityGapException);
  }

  @Test
  public void noDeviceIsPlain() {
    assertFalse(
        LaunchBundle.refusal("refused", Collections.singletonList(LoadOutcome.NO_DEVICE))
            instanceof CapabilityGapException);
  }

  @Test
  public void selectedOutcomeIsNegatedNativeValue() {
    assertTrue(
        LaunchBundle.refusal("refused", -LoadOutcome.LACKS.value())
            instanceof CapabilityGapException);
  }

  @Test
  public void emptyRefusalsArePlain() {
    assertFalse(
        LaunchBundle.refusal("refused", Collections.<LoadOutcome>emptyList())
            instanceof CapabilityGapException);
  }
}
