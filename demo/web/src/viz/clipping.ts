// A long text cut down to what its picture is about, as an article is cut
// out of a newspaper: a few words around each mark, and the rest left out.

import type { Span } from "./moneydata.js";

/** A stretch of a paragraph: words as they stand, a mark by its place in the list, or a gap where words are left out. */
export type Piece = { words: string } | { mark: number; words: string } | { gap: number };

export interface Reach {
  /** How many words before and after a mark stay with it. */
  before: number;
  after: number;
  /** A text of at most this many characters is not cut. */
  whole: number;
}

/** A gap of this many words or fewer is not worth its dots. */
const SMALL = 2;

/** Whether a word is the last of its sentence. */
const ends = (word: string): boolean => /[.!?]["'”’)]*$/.test(word);

/** Which words of a paragraph stay: those near a mark in its sentence, and those of a small gap between two of them or at an end. */
function kept(words: readonly (Span & { text: string })[], marks: readonly Span[], { before, after }: Reach): boolean[] {
  const stay = words.map(() => false);
  for (const m of marks) {
    const [first, last] = [words.findIndex((w) => w.end > m.start), words.findLastIndex((w) => w.start < m.end)];
    stay.fill(true, first, last + 1);
    for (let k = first - 1; k >= 0 && k >= first - before && !ends(words[k].text); k--) stay[k] = true;
    for (let k = last + 1; k < words.length && k <= last + after && !ends(words[k - 1].text); k++) stay[k] = true;
  }
  let from = 0;
  for (let k = 0; k <= stay.length; k++) {
    if (k < stay.length && !stay[k]) continue;
    // A paragraph in which nothing stays is one gap from end to end, however small.
    if (k - from <= SMALL && !(from === 0 && k === stay.length)) stay.fill(true, from, k);
    from = k + 1;
  }
  return stay;
}

/**
 * The paragraphs of `text` with something marked, each in pieces. `marks`
 * are in the order of the text, and none covers another. A gap says how
 * many words it leaves out.
 */
export function clipping(text: string, marks: readonly Span[], reach: Reach): Piece[][] {
  const out: Piece[][] = [];
  for (const paragraph of text.matchAll(/[^\n]+/g)) {
    const [start, end] = [paragraph.index, paragraph.index + paragraph[0].length];
    const words = [...paragraph[0].matchAll(/\S+/g)].map((m) => ({ start: start + m.index, end: start + m.index + m[0].length, text: m[0] }));
    const its = marks.map((m, mark) => ({ ...m, mark })).filter((m) => m.start < end && m.end > start);
    const stay = text.length <= reach.whole ? words.map(() => true) : kept(words, its, reach);
    if (!stay.includes(true)) continue;
    const pieces: Piece[] = [];
    for (let k = 0; k < words.length; ) {
      let to = k;
      while (to < words.length && stay[to] === stay[k]) to++;
      if (stay[k]) pieces.push(...stretch(text, { start: words[k].start, end: words[to - 1].end }, its));
      else pieces.push({ gap: to - k });
      k = to;
    }
    out.push(pieces);
  }
  return out;
}

/** The words of `span`, cut at the marks in it. */
function stretch(text: string, span: Span, marks: readonly (Span & { mark: number })[]): Piece[] {
  const out: Piece[] = [];
  let at = span.start;
  const words = (end: number): void => void (end > at && out.push({ words: text.slice(at, end) }));
  for (const { start, end, mark } of marks) {
    if (start < at || end > span.end) continue;
    words(start);
    out.push({ mark, words: text.slice(start, end) });
    at = end;
  }
  words(span.end);
  return out;
}
