// The frames of the `run offsets` figure: a cursor on a text counted in
// three units, stopping where the counts first run apart, once after
// each kind of character that takes a different number of bytes and
// UTF-16 units, then on a word the server found, with its place in all
// three. A frame is data; the ladder (learn/ladder.ts) draws it.

import { written } from "./cardlayout.js";
import { UNIT_NAME } from "./ladder.js";
import { charAt, UNITS, type Counts, type Unit } from "./units.js";

/** A word the server found: its span in the unit asked, and the characters it covers. */
export interface FoundWord {
  start: number;
  end: number;
  /** Cells `[from, to)`. */
  from: number;
  to: number;
  text: string;
}

export interface OffsetFrame {
  says: string;
  /** The cursor's place: before cell `cursor`, the number of cells at the end of the text. */
  cursor: number;
  /** The word lit, or null. */
  focus: number | null;
}

/**
 * The server's spans as words of the text, or null when one of them does
 * not start or end where a character starts in `unit` as the page counts
 * the text: then the page draws only the server's numbers.
 */
export function wordsOf(c: Counts, unit: Unit, spans: readonly { start: number; end: number }[]): FoundWord[] | null {
  const out: FoundWord[] = [];
  for (const s of spans) {
    let from: number, to: number;
    try {
      [from, to] = [charAt(c, unit, s.start), charAt(c, unit, s.end)];
    } catch {
      return null;
    }
    if (to < from) return null;
    out.push({ start: s.start, end: s.end, from, to, text: c.chars.slice(from, to).join("") });
  }
  return out;
}

/** `1 UTF-16 unit`, `2 bytes`. */
export function count(n: number, unit: Unit): string {
  return `${n} ${n === 1 ? UNIT_NAME[unit].one : UNIT_NAME[unit].many}`;
}

/** A character in quotes, as running text writes it. */
const quoted = (ch: string): string => `"${written(ch)}"`;

/** The places of a cursor at cell `i`, in the three units. */
export function placesAt(c: Counts, i: number): Record<Unit, number> {
  return { utf8: c.utf8[i], utf16: c.utf16[i], codePoint: c.codePoint[i] };
}

export function story(c: Counts, words: readonly FoundWord[], asked: Unit): OffsetFrame[] {
  const n = c.chars.length;
  const width = (i: number, u: Unit): number => c[u][i + 1] - c[u][i];
  // The first character of each kind that is not one of every unit, by its bytes and UTF-16 units.
  const firsts: number[] = [];
  const seen = new Set<string>();
  for (let i = 0; i < n; i++) {
    if (width(i, "utf8") === 1) continue;
    const kind = `${width(i, "utf8")} ${width(i, "utf16")}`;
    if (seen.has(kind)) continue;
    seen.add(kind);
    firsts.push(i);
  }
  const frames: OffsetFrame[] = [];
  const lead = "An offset is a count from the start of the text.";
  if (!firsts.length) {
    frames.push({ says: `${lead} Every character of this text is one byte, one UTF-16 unit and one code point, so the three counts never differ.`, cursor: 0, focus: null });
  } else {
    frames.push({ says: `${lead} The server can count in three units, and for this text they do not agree.`, cursor: 0, focus: null });
    const first = firsts[0];
    if (first > 0) frames.push({ says: `Up to here every character is one byte, one UTF-16 unit and one code point, so all three counters read ${first}.`, cursor: first, focus: null });
    firsts.forEach((i, k) => {
      const [b, w] = [width(i, "utf8"), width(i, "utf16")];
      const still = w > 1 ? `, and it is still 1 code point` : "";
      const after = placesAt(c, i + 1);
      const read = k === 0 ? `${count(after.utf8, "utf8")}, ${count(after.utf16, "utf16")} and ${count(after.codePoint, "codePoint")}` : `${after.utf8}, ${after.utf16} and ${after.codePoint}`;
      frames.push({ says: `${quoted(c.chars[i])} takes ${count(b, "utf8")} and ${count(w, "utf16")}${still}. After it the counters read ${read}.`, cursor: i + 1, focus: null });
    });
  }
  if (words.length) {
    const last = firsts.length ? firsts[firsts.length - 1] + 1 : n;
    let w = words.findIndex((x) => x.from >= last);
    if (w < 0) w = words.length - 1;
    const word = words[w];
    const at = placesAt(c, word.from);
    frames.push({
      says: `The word "${written(word.text)}" starts at byte ${at.utf8}, at UTF-16 unit ${at.utf16} and at code point ${at.codePoint}. The server was asked for ${UNIT_NAME[asked].long} and gave ${word.start} to ${word.end}.`,
      cursor: word.from,
      focus: w,
    });
  }
  frames.push({ says: "Choose another unit under Count in and run it again. The words stay where they are, and only their offsets change.", cursor: frames[frames.length - 1].cursor, focus: null });
  return frames;
}

/** What the line under the ladder reads for a cursor at cell `i`, with the word it is in, if any. */
export function readsAt(c: Counts, words: readonly FoundWord[], i: number): string {
  const p = placesAt(c, i);
  const where = `byte ${p.utf8}, UTF-16 unit ${p.utf16}, code point ${p.codePoint}`;
  const ch = c.chars[i];
  const before = ch === undefined ? `At the end of the text: ${where}.` : ch === " " ? `Before a space: ${where}.` : `Before ${quoted(ch)}: ${where}.`;
  const w = words.find((x) => i >= x.from && i < x.to);
  return w ? `${before} ${wordReads(c, w)}` : before;
}

/** A word's place in all three units. */
export function wordReads(c: Counts, w: FoundWord): string {
  const range = (u: Unit): string => `${UNIT_NAME[u].many} ${c[u][w.from]} to ${c[u][w.to]}`;
  return `"${written(w.text)}": ${UNITS.map(range).join(", ")}.`;
}
