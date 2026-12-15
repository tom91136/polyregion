package polyregion.javalang;

public abstract class CompiledRegion extends CompiledLaunch implements OffloadExecutable {

  @Override
  public final Object invoke(Object[] captured) {
    return Launch.region(this, captured);
  }
}
