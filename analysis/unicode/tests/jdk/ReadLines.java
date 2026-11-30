import java.io.BufferedReader;
import java.io.IOException;
import java.io.StringReader;

/**
 * Prints what {@code BufferedReader.readLine} makes of short texts: every text
 * of up to five characters over a letter, a line feed and a carriage return,
 * then a few with the other Unicode line ends and characters outside ASCII.
 * One line per text: the text, then each line it reads in square brackets,
 * with a line feed written {@code \n}, a carriage return {@code \r} and a
 * character outside ASCII {@code \}{@code uXXXX}.
 * {@code tests/vectors/read-lines.txt} is this program's output, and the
 * lines test of turbo-unicode reads it.
 */
public final class ReadLines {

  private static final char[] ALPHABET = {'a', '\n', '\r'};

  private static final String[] OTHERS = {
      "a\u0085b c d\n",
      "\u000bx\u000cy\n",
      "é\r日\n😀\r\n",
      "one\r\ntwo\rthree\nfour",
      "﻿a\n\n\nb\r\r\rc\r\n\r\n\r\n",
  };

  private ReadLines() {
  }

  public static void main(String[] args) throws IOException {
    StringBuilder out = new StringBuilder();
    for (int length = 0; length <= 5; length++) {
      int count = 1;
      for (int i = 0; i < length; i++) {
        count *= ALPHABET.length;
      }
      for (int n = 0; n < count; n++) {
        StringBuilder text = new StringBuilder();
        int rest = n;
        for (int i = 0; i < length; i++) {
          text.append(ALPHABET[rest % ALPHABET.length]);
          rest /= ALPHABET.length;
        }
        print(out, text.toString());
      }
    }
    for (String text : OTHERS) {
      print(out, text);
    }
    System.out.print(out);
  }

  private static void print(StringBuilder out, String text) throws IOException {
    escape(out, text);
    BufferedReader reader = new BufferedReader(new StringReader(text));
    for (String line = reader.readLine(); line != null; line = reader.readLine()) {
      out.append(" [");
      escape(out, line);
      out.append(']');
    }
    out.append('\n');
  }

  private static void escape(StringBuilder out, String text) {
    for (int i = 0; i < text.length(); i++) {
      char c = text.charAt(i);
      if (c == '\n') {
        out.append("\\n");
      } else if (c == '\r') {
        out.append("\\r");
      } else if (c < 0x20 || c > 0x7e) {
        out.append(String.format("\\u%04x", (int) c));
      } else {
        out.append(c);
      }
    }
  }
}
