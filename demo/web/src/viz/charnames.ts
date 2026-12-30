// What the lesson pages call the characters a reader cannot see, or
// cannot tell apart: a name for a sentence ("soft hyphen"), a short
// label for a picture (`SHY`), and the code point (`U+00AD`). A
// character nobody can see is always shown: in running text as its
// escape (`\u{AD}`), in a picture as its label, and by code point with
// its name where there is room.

/** A named character: its name in a sentence, lower case, and its label in a picture. */
interface Named {
  name: string;
  label: string;
}

const NAMED: ReadonlyMap<number, Named> = new Map([
  [0x00ad, { name: "soft hyphen", label: "SHY" }],
  [0x00a0, { name: "no-break space", label: "NBSP" }],
  [0x202f, { name: "narrow no-break space", label: "NNBSP" }],
  [0x200b, { name: "zero width space", label: "ZWSP" }],
  [0x200c, { name: "zero width non-joiner", label: "ZWNJ" }],
  [0x200d, { name: "zero width joiner", label: "ZWJ" }],
  [0x2060, { name: "word joiner", label: "WJ" }],
  [0xfeff, { name: "byte order mark", label: "BOM" }],
  [0x200e, { name: "left-to-right mark", label: "LRM" }],
  [0x200f, { name: "right-to-left mark", label: "RLM" }],
  [0x0009, { name: "tab", label: "TAB" }],
  [0x000a, { name: "line break", label: "LF" }],
  [0x000d, { name: "carriage return", label: "CR" }],
  [0x3000, { name: "ideographic space", label: "IDSP" }],
]);

/** The combining marks the lesson names; any other is named by its code point. */
const COMBINING: ReadonlyMap<number, string> = new Map([
  [0x0301, "combining acute accent"],
  [0x0300, "combining grave accent"],
  [0x0302, "combining circumflex"],
  [0x0307, "combining dot above"],
  [0x0308, "combining diaeresis"],
  [0x0323, "combining dot below"],
  [0x0327, "combining cedilla"],
]);

/** The dotted circle a combining mark is drawn on. */
export const DOTTED = "\u25cc";

const cpOf = (ch: string): number => ch.codePointAt(0) as number;

/** `U+00AD`: a code point as it is written, four hex digits at least. */
export function codePoint(ch: string): string {
  return `U+${cpOf(ch).toString(16).toUpperCase().padStart(4, "0")}`;
}

/** Every code point of `text`, `U+0065 U+0301`. */
export function codePoints(text: string): string {
  return [...text].map(codePoint).join(" ");
}

/** Whether a character is a combining mark, which sits on the character before it. */
export function combining(ch: string): boolean {
  return /^\p{M}$/u.test(ch);
}

/** Whether a reader never sees the character at all: a format character such as a soft hyphen or a zero width space. */
export function invisible(ch: string): boolean {
  return /^\p{Cf}$/u.test(ch);
}

/** Whether a character is white space: what `\s` matches, which takes in U+00A0, U+202F and U+3000. */
export function white(ch: string): boolean {
  return /^\s$/u.test(ch);
}

/**
 * Whether a picture draws the character as a label in place of its
 * glyph: a character a reader cannot see, or cannot tell from a plain
 * space or line break. The plain space U+0020 is not one.
 */
export function labelled(ch: string): boolean {
  return NAMED.has(cpOf(ch)) || invisible(ch) || (white(ch) && ch !== " ") || /^\p{Cc}$/u.test(ch);
}

/** The label a picture draws for a labelled character: `SHY`, or the code point for one the lesson does not name. */
export function labelOf(ch: string): string {
  return NAMED.get(cpOf(ch))?.label ?? codePoint(ch);
}

/** The character's name in a sentence, lower case, or none for one the lesson does not name. */
export function nameOf(ch: string): string | undefined {
  const cp = cpOf(ch);
  if (cp === 0x20) return "space";
  return NAMED.get(cp)?.name ?? COMBINING.get(cp);
}

/** How a character stands in a picture's legend or a table: its label, a combining mark on its dotted circle, a dot for a space, or itself. */
export function glyphOf(ch: string): string {
  if (labelled(ch)) return labelOf(ch);
  if (combining(ch)) return DOTTED + ch;
  if (ch === " ") return "\u00b7";
  return ch;
}

/** `soft hyphen (U+00AD)`, or `character (U+2061)` for one the lesson does not name; plural with `many`. */
export function named(ch: string, many = false): string {
  const name = nameOf(ch) ?? "character";
  return `${name}${many ? "s" : ""} (${codePoint(ch)})`;
}

/** Whether `name` takes "an": a name that starts with a vowel sound. */
export function article(name: string): "a" | "an" {
  return /^[aeiou]/i.test(name) ? "an" : "a";
}

/**
 * A text as running prose writes it: a character a reader cannot see,
 * or a combining mark, as its escape (`\u{AD}`, `\u{301}`); a line
 * break and a plain space stay as they are; everything else as itself.
 */
export function escaped(text: string): string {
  let out = "";
  for (const ch of text) {
    if (ch === " " || ch === "\n" || !(labelled(ch) || combining(ch))) out += ch;
    else out += `\\u{${cpOf(ch).toString(16).toUpperCase()}}`;
  }
  return out;
}
