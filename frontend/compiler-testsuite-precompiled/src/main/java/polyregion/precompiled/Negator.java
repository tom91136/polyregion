package polyregion.precompiled;

public final class Negator implements Scorer {

  @Override
  public int score(int x) {
    return -x;
  }
}
