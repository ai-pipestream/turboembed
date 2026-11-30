import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * Prints what {@code java.util.Random} draws, one line per seed and method:
 * the seed, the method, its argument where it takes one, then the draws of a
 * generator made new from that seed. A float and a double are printed as the
 * hexadecimal of their bits, a boolean as 0 or 1. A {@code shuffle} line is
 * {@code Collections.shuffle} of the integers below its argument, and a
 * {@code reseed} line is one Gaussian, {@code setSeed} of the same seed, then
 * two more. {@code tests/fixtures/draws.txt} is this program's output, and the
 * draws test of turbo-random reads it.
 */
public final class Draws {

  private static final long[] SEEDS = {
      0L, 1L, 23L, 42L, 429L, 20260905L, -1L, Long.MIN_VALUE, Long.MAX_VALUE, (1L << 48) + 5,
  };

  private static final int[] BOUNDS = {
      1, 2, 3, 7, 10, 16, 1000, 1 << 30, (1 << 30) + 1, Integer.MAX_VALUE,
  };

  private static final int[] SIZES = {0, 1, 2, 3, 10, 100};

  private static final int DRAWS = 8;

  private Draws() {
  }

  public static void main(String[] args) {
    StringBuilder out = new StringBuilder();
    for (long seed : SEEDS) {
      Random r = new Random(seed);
      out.append(seed).append(" next_int");
      for (int i = 0; i < DRAWS; i++) {
        out.append(' ').append(r.nextInt());
      }
      out.append('\n');
      for (int bound : BOUNDS) {
        r = new Random(seed);
        out.append(seed).append(" next_int_bounded ").append(bound);
        for (int i = 0; i < DRAWS; i++) {
          out.append(' ').append(r.nextInt(bound));
        }
        out.append('\n');
      }
      r = new Random(seed);
      out.append(seed).append(" next_long");
      for (int i = 0; i < DRAWS; i++) {
        out.append(' ').append(r.nextLong());
      }
      out.append('\n');
      r = new Random(seed);
      out.append(seed).append(" next_boolean");
      for (int i = 0; i < DRAWS; i++) {
        out.append(' ').append(r.nextBoolean() ? 1 : 0);
      }
      out.append('\n');
      r = new Random(seed);
      out.append(seed).append(" next_float");
      for (int i = 0; i < DRAWS; i++) {
        out.append(' ').append(Integer.toHexString(Float.floatToRawIntBits(r.nextFloat())));
      }
      out.append('\n');
      r = new Random(seed);
      out.append(seed).append(" next_double");
      for (int i = 0; i < DRAWS; i++) {
        out.append(' ').append(Long.toHexString(Double.doubleToRawLongBits(r.nextDouble())));
      }
      out.append('\n');
      r = new Random(seed);
      out.append(seed).append(" next_gaussian");
      for (int i = 0; i < DRAWS; i++) {
        out.append(' ').append(Long.toHexString(Double.doubleToRawLongBits(r.nextGaussian())));
      }
      out.append('\n');
      r = new Random(seed);
      out.append(seed).append(" reseed");
      out.append(' ').append(Long.toHexString(Double.doubleToRawLongBits(r.nextGaussian())));
      r.setSeed(seed);
      out.append(' ').append(Long.toHexString(Double.doubleToRawLongBits(r.nextGaussian())));
      out.append(' ').append(Long.toHexString(Double.doubleToRawLongBits(r.nextGaussian())));
      out.append('\n');
      for (int size : SIZES) {
        List<Integer> items = new ArrayList<>();
        for (int i = 0; i < size; i++) {
          items.add(i);
        }
        Collections.shuffle(items, new Random(seed));
        out.append(seed).append(" shuffle ").append(size);
        for (int item : items) {
          out.append(' ').append(item);
        }
        out.append('\n');
      }
    }
    System.out.print(out);
  }
}
