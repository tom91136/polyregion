package polyregion.javalang;

import java.nio.ByteBuffer;
import java.util.concurrent.CompletableFuture;
import java.util.function.Consumer;
import polyregion.jvm.runtime.Completion;
import polyregion.jvm.runtime.Residency;

public final class ResidencyFutures {

  private ResidencyFutures() {}

  private static CompletableFuture<Void> adapt(Consumer<Completion> start) {
    CompletableFuture<Void> future = new CompletableFuture<>();
    try {
      start.accept(
          failure -> {
            if (failure == null) future.complete(null);
            else future.completeExceptionally(failure);
          });
    } catch (Throwable t) {
      future.completeExceptionally(t);
    }
    return future;
  }

  public static CompletableFuture<Void> upload(Residency residency, ByteBuffer... buffers) {
    return adapt(cb -> residency.uploadAll(cb, buffers));
  }

  public static CompletableFuture<Void> download(Residency residency, ByteBuffer... buffers) {
    return adapt(cb -> residency.downloadAll(cb, buffers));
  }
}
