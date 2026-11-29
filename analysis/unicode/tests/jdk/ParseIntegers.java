import java.util.Random;

/**
 * Prints what {@code Integer.parseInt} and {@code Long.parseLong} make of
 * texts, one text a line: the text's UTF-16 units in hexadecimal with a
 * space between them, then the {@code int} and then the {@code long} it
 * reads, each after {@code " | "}, with {@code NFE} where the method throws
 * a {@code NumberFormatException}. The texts are signs, zeros, the ends of
 * both ranges, texts that are no integer, every decimal digit the JDK
 * knows as a text of its own, inside the Basic Multilingual Plane and
 * outside it, numbers that pass from ASCII digits to another script's, and
 * seeded random numbers, some with their digits written in another
 * script. {@code tests/vectors/parse-integers.txt} is this program's
 * output, and the integers test of turbo-unicode reads it.
 */
public final class ParseIntegers {

  private static final String[] TEXTS = {
      "", "+", "-", "0", "-0", "+0", "7", "+7", "-7", "00012", "-00012", "+00012", "--5", "+-5", "-+5", "++5", "5-",
      "5+", " 5", "5 ", "\t5", "5\n", " 5", "1e3", "1.0", "1.", ".5", "0x10", "1_000", "1,000", "12a", "a12", "a",
      "z", "A", "Z", "ａ", "\u0000", "5\u0000", "١٢٣", "-٣", "+٣", "１２",
      "1٢３", "०१२", "𝟏𝟐", "1𝟐", "𐒡", "²",
      "½", "①", "Ⅷ", "௰", "〇", "一", "−" + "5", "－5", "＋5", "2147483647",
      "2147483648", "+2147483647", "-2147483648", "-2147483649", "9223372036854775807", "9223372036854775808",
      "+9223372036854775807", "-9223372036854775808", "-9223372036854775809", "99999999999999999999",
      "-99999999999999999999", "0000000000000000000000000000002147483647",
      "-0000000000000000000000000000009223372036854775808", "0000000000000000000000000000009223372036854775808",
      "٢١٤٧٤٨٣٦٤٧",
      "٢١٤٧٤٨٣٦٤٨",
      "-٩٢٢٣٣٧٢٠٣٦٨٥٤٧٧٥٨٠٨",
      "922337203685477580\u0667", "922337203685477580\u0668", "-922337203685477580\u0668",
      "-922337203685477580\u0669", "214748364\u0667", "214748364\u0668", "-214748364\u0668", "-214748364\u0669",
      "99999999999999999999\u0663", "1a\u0663", "\u06631", "1\u06632", "+1\u0663", "-1\u0663", "12\u00e9",
  };

  private static final StringBuilder OUT = new StringBuilder(1 << 16);

  private ParseIntegers() {
  }

  private static void line(String text) {
    for (int i = 0; i < text.length(); i++) {
      if (i > 0) {
        OUT.append(' ');
      }
      OUT.append(String.format("%04x", (int) text.charAt(i)));
    }
    OUT.append(" | ");
    try {
      OUT.append(Integer.parseInt(text));
    } catch (NumberFormatException e) {
      OUT.append("NFE");
    }
    OUT.append(" | ");
    try {
      OUT.append(Long.parseLong(text));
    } catch (NumberFormatException e) {
      OUT.append("NFE");
    }
    OUT.append('\n');
  }

  public static void main(String[] args) {
    for (String text : TEXTS) {
      line(text);
    }
    for (int cp = 0; cp <= Character.MAX_CODE_POINT; cp++) {
      if (Character.isDigit(cp)) {
        line(new String(Character.toChars(cp)));
      }
    }
    Random r = new Random(2647);
    int[] zeros = {'0', 0x0660, 0x06f0, 0x0966, 0x0e50, 0xff10};
    for (int i = 0; i < 300; i++) {
      long value = switch (i % 3) {
        case 0 -> r.nextLong();
        case 1 -> r.nextInt();
        default -> r.nextInt(2000) - 1000;
      };
      String plain = Long.toString(Math.abs(value) < 0 ? 0 : Math.abs(value));
      int zero = zeros[r.nextInt(zeros.length)];
      StringBuilder text = new StringBuilder();
      if (value < 0) {
        text.append('-');
      } else if (r.nextInt(4) == 0) {
        text.append('+');
      }
      for (int pad = r.nextInt(3); pad > 0; pad--) {
        text.append((char) zero);
      }
      for (int k = 0; k < plain.length(); k++) {
        text.append((char) (zero + plain.charAt(k) - '0'));
      }
      line(text.toString());
    }
    System.out.print(OUT);
  }
}
