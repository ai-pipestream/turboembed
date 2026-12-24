// One place in a text, counted three ways. The server gives an offset in
// the unit a request asks for: UTF-8 bytes, UTF-16 code units or code
// points. A character is one code point; it is one to four bytes and one
// or two UTF-16 units. The counts agree only while the text is ASCII.

/** A byte span is part of a document. An initial U+FEFF belongs to the text and counts towards its offsets. */
export const spanDecoder = new TextDecoder("utf-8", { ignoreBOM: true });

/** A unit a place in a text is counted in, in the server's order (`OffsetMode`). */
export type Unit = "utf8" | "utf16" | "codePoint";

export const UNITS: readonly Unit[] = ["utf8", "utf16", "codePoint"];

/** The start of every character of a text in each unit, with the end of the text as a last entry. */
export interface Counts {
  /** The characters (code points), in order. */
  chars: string[];
  utf8: number[];
  utf16: number[];
  codePoint: number[];
}

/** How many UTF-8 bytes one code point takes. */
export function bytesOf(codePoint: number): number {
  return codePoint < 0x80 ? 1 : codePoint < 0x800 ? 2 : codePoint < 0x10000 ? 3 : 4;
}

/**
 * Counts `text` in all three units. A lone surrogate, which is not a
 * character, is counted as the three bytes its replacement takes when the
 * text is sent, as `TextEncoder` writes it.
 */
export function counts(text: string): Counts {
  const out: Counts = { chars: [], utf8: [0], utf16: [0], codePoint: [0] };
  let [b, w, n] = [0, 0, 0];
  for (const ch of text) {
    const cp = ch.codePointAt(0) as number;
    const lone = ch.length === 1 && cp >= 0xd800 && cp <= 0xdfff;
    b += lone ? 3 : bytesOf(cp);
    w += ch.length;
    n += 1;
    out.chars.push(ch);
    out.utf8.push(b);
    out.utf16.push(w);
    out.codePoint.push(n);
  }
  return out;
}

/**
 * The index of the character that starts at `offset` in `unit` (the
 * number of characters when it is the end of the text). Throws when the
 * offset is inside a character or outside the text, as the server
 * refuses such an offset and never moves it.
 */
export function charAt(c: Counts, unit: Unit, offset: number): number {
  const starts = c[unit];
  let [lo, hi] = [0, starts.length - 1];
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (starts[mid] < offset) lo = mid + 1;
    else hi = mid;
  }
  if (starts[lo] !== offset) {
    throw new Error(offset < 0 || offset > starts[starts.length - 1] ? `offset ${offset} is outside the text` : `offset ${offset} is inside a character`);
  }
  return lo;
}

/** An offset in one unit as the same place in another. */
export function convert(c: Counts, from: Unit, to: Unit, offset: number): number {
  return c[to][charAt(c, from, offset)];
}

/** The text between two offsets of one unit. */
export function slice(c: Counts, unit: Unit, start: number, end: number): string {
  return c.chars.slice(charAt(c, unit, start), charAt(c, unit, end)).join("");
}
