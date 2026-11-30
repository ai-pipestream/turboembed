import java.util.Random;

/**
 * Prints what {@code Double.toString} and {@code Float.toString} give, one
 * value a line: {@code d} or {@code f}, the hexadecimal of the value's bits,
 * then the text. The values are the zeros, the infinities, a NaN, the least
 * and the greatest finite values, every power of two a double or a float
 * holds, every power of ten with the value on either side of it, and seeded
 * random bits of either sign. {@code tests/fixtures/number-text.txt} is this
 * program's output, and the number text test of turbo-train reads it.
 */
public final class NumberText {

  private static final StringBuilder OUT = new StringBuilder(1 << 18);

  private NumberText() {
  }

  private static void d(double x) {
    OUT.append("d ").append(Long.toHexString(Double.doubleToRawLongBits(x))).append(' ').append(Double.toString(x))
        .append('\n');
  }

  private static void f(float x) {
    OUT.append("f ").append(Integer.toHexString(Float.floatToRawIntBits(x))).append(' ').append(Float.toString(x))
        .append('\n');
  }

  public static void main(String[] args) {
    double[] doubles = {
        0.0, -0.0, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.MIN_VALUE,
        -Double.MIN_VALUE, Double.MIN_NORMAL, Double.MAX_VALUE, -Double.MAX_VALUE,
    };
    for (double x : doubles) {
      d(x);
    }
    for (int e = -1074; e <= 1023; e++) {
      d(Math.scalb(1.0, e));
    }
    for (int e = -323; e <= 308; e++) {
      double p = Double.parseDouble("1e" + e);
      d(Math.nextDown(p));
      d(p);
      d(Math.nextUp(p));
    }
    Random r = new Random(2645);
    for (int i = 0; i < 500; i++) {
      double x = Double.longBitsToDouble(r.nextLong());
      if (!Double.isNaN(x) && !Double.isInfinite(x)) {
        d(x);
      }
    }
    float[] floats = {
        0.0f, -0.0f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.MIN_VALUE, -Float.MIN_VALUE,
        Float.MIN_NORMAL, Float.MAX_VALUE, -Float.MAX_VALUE,
    };
    for (float x : floats) {
      f(x);
    }
    for (int e = -149; e <= 127; e++) {
      f(Math.scalb(1.0f, e));
    }
    for (int e = -44; e <= 38; e++) {
      float p = Float.parseFloat("1e" + e);
      f(Math.nextDown(p));
      f(p);
      f(Math.nextUp(p));
    }
    for (int i = 0; i < 500; i++) {
      float x = Float.intBitsToFloat(r.nextInt());
      if (!Float.isNaN(x) && !Float.isInfinite(x)) {
        f(x);
      }
    }
    System.out.print(OUT);
  }
}
