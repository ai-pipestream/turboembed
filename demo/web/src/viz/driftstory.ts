// What `run drift` tells: a list of words that stays as it is, and the
// documents that come in one after another. The words of a document that
// are not on the list fall into a pile beside it, and the pile grows.
// learn/shelfview.ts draws the list and the pile.

import { quoted, say, count, listed, type Sentence } from "./sentence.js";
import type { RankFrame, RankRow, Words } from "./rankrow.js";

/** One word of a text and its stem, as the server cut it. */
export interface Stemmed {
  text: string;
  stem: string;
  start: number;
}

export interface Arrival {
  text: string;
  /** The share of its words that are outside, from 0 to 1, and their stems, once each: both from the server's report. */
  ratio: number;
  outside: readonly string[];
  words: readonly Stemmed[];
}

export interface DriftDoc {
  /** The words of the list with their stems, and how many lines they came from. */
  list: readonly Stemmed[];
  lines: number;
  arrivals: readonly Arrival[];
}

export const percent = (ratio: number): string => `${(100 * ratio).toFixed(1)}%`;

/** The words of a document that are outside, by their stems. */
const strange = (a: Arrival): Stemmed[] => a.words.filter((w) => a.outside.includes(w.stem));

/** Whether the words that are marked add up to what the report says. */
export const agrees = (a: Arrival): boolean => a.words.length > 0 && Math.abs(strange(a).length / a.words.length - a.ratio) < 1e-6;

const out = (a: Arrival): number => strange(a).length;

/** The document cut into words that are marked and text that is not. */
export function marked(a: Arrival): Words[] {
  const words: Words[] = [];
  let at = 0;
  for (const w of strange(a)) {
    if (w.start > at) words.push({ text: a.text.slice(at, w.start) });
    words.push({ text: w.text, mark: true });
    at = w.start + w.text.length;
  }
  if (at < a.text.length) words.push({ text: a.text.slice(at) });
  return words;
}

/** What lies outside after `n` documents, in the order it came, and the number of the document each came with first. */
export function pile(doc: DriftDoc, n: number): { stem: string; first: number }[] {
  const seen = new Map<string, number>();
  doc.arrivals.slice(0, n).forEach((a, i) => a.outside.forEach((stem) => seen.has(stem) || seen.set(stem, i)));
  return [...seen].map(([stem, first]) => ({ stem, first }));
}

/** The words of the list that a document uses. */
export const used = (doc: DriftDoc, i: number): Set<string> => {
  const stems = new Set(doc.arrivals[i]?.words.map((w) => w.stem));
  return new Set(doc.list.filter((w) => stems.has(w.stem)).map((w) => w.text));
};

function arrives(doc: DriftDoc, i: number): Sentence {
  const a = doc.arrivals[i];
  const size = count(a.words.length, "word");
  if (!a.outside.length) return say`${quoted(a.text)}. All ${size} are on the list. The reading is ${percent(a.ratio)}.`;
  const known = pile(doc, i).map((p) => p.stem);
  const again = [...new Set(strange(a).filter((w) => known.includes(w.stem)).map((w) => w.text))];
  const more = again.length ? ` ${listed(again.map(quoted))} ${again.length === 1 ? "was" : "were"} here before, and still ${again.length === 1 ? "isn't" : "aren't"} on the list.` : "";
  const all = out(a) === a.words.length;
  return say`${quoted(a.text)}. ${all ? `None of its ${size} is on the list` : `${out(a)} of its ${size} ${out(a) === 1 ? "isn't" : "aren't"} on the list`}, so the reading is ${percent(a.ratio)}.${more}`;
}

export function driftStory(doc: DriftDoc): RankFrame[] {
  const row = (a: Arrival, i: number, now: boolean): RankRow => ({ key: i, place: String(i + 1), words: marked(a), note: a.outside.length ? `outside: ${a.outside.join(", ")}` : "nothing outside", bar: [{ share: a.ratio, hue: 5 }], score: percent(a.ratio), told: now });
  // A document that has not come yet keeps its row, so that nothing under the list moves when it does.
  const later = (_: Arrival, i: number): RankRow => ({ key: i, place: "", words: [{ text: "\u2026" }], note: "", bar: [], score: "" });
  return [
    { says: say`The list has ${count(doc.list.length, "word")}, learned from ${count(doc.lines, "line")}. It stays like this from now on. No document has come in yet.`, rows: doc.arrivals.map(later) },
    ...doc.arrivals.map((_, k) => ({ says: arrives(doc, k), rows: doc.arrivals.map((a, i) => (i > k ? later(a, i) : row(a, i, i === k))) })),
  ];
}

export function driftReads(doc: DriftDoc, i: number): Sentence {
  const a = doc.arrivals[i];
  return say`Report ${i + 1}. ${percent(a.ratio)} outside, ${out(a)} of ${count(a.words.length, "word")}.${a.outside.length ? ` Terms: ${a.outside.join(", ")}.` : ""}`;
}

export const driftRows = (doc: DriftDoc): { key: number; cells: string[] }[] => doc.arrivals.map((a, i) => ({ key: i, cells: [String(i + 1), a.text, a.outside.join(", ") || "(none)", percent(a.ratio)] }));
