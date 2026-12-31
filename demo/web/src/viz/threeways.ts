// What `run entities` tells with `method: all`: the same text read by the
// rules, by a tagger and by a model that is given its labels, one after
// another. A name that two of them find is one row with one hue, also
// when they do not agree where it begins. learn/waysview.ts draws it.

import { count, listed, quoted, say, type Sentence } from "./sentence.js";

export interface Found {
  start: number;
  end: number;
  kind: string;
}

export interface Way {
  name: string;
  /** What the frame says of the method before it says what it found. */
  about: string;
  /** Whether the frame speaks of it as of many. */
  many?: boolean;
  /** What it found, or null when the server has no model for it. */
  found: readonly Found[] | null;
}

export interface WaysDoc {
  text: string;
  ways: readonly Way[];
}

/** One name of the text, with what each way made of it. */
export interface Row {
  start: number;
  end: number;
  by: readonly (Found | null)[];
}

/** The rows of the figure: mentions of different ways that overlap are one row. */
export function rowsOf(doc: WaysDoc): Row[] {
  const all = doc.ways.flatMap((way, w) => (way.found ?? []).map((f) => ({ f, w }))).sort((a, b) => a.f.start - b.f.start || b.f.end - a.f.end);
  const rows: { start: number; end: number; by: (Found | null)[] }[] = [];
  for (const { f, w } of all) {
    const last = rows.at(-1);
    if (last && f.start < last.end && last.by[w] === null) {
      last.by[w] = f;
      last.end = Math.max(last.end, f.end);
    } else rows.push({ start: f.start, end: f.end, by: doc.ways.map((_, i) => (i === w ? f : null)) });
  }
  return rows;
}

const letter = (c: string | undefined): boolean => c !== undefined && c.toLowerCase() !== c.toUpperCase();

/** A name's last word where it stands alone and no way marks it, such as the second "Fogg": the word, and where it starts. */
export function alone(doc: WaysDoc): { word: string; at: number } | null {
  const rows = rowsOf(doc);
  for (const row of rows) {
    const words = doc.text.slice(row.start, row.end).split(" ");
    const word = words.at(-1)!;
    if (words.length < 2 || ![...word].every(letter)) continue;
    for (let at = doc.text.indexOf(word); at >= 0; at = doc.text.indexOf(word, at + word.length)) {
      const inside = rows.some((r) => at < r.end && r.start < at + word.length);
      if (!inside && !letter(doc.text[at - 1]) && !letter(doc.text[at + word.length])) return { word, at };
    }
  }
  return null;
}

const named = (doc: WaysDoc, f: Found): string => `${quoted(doc.text.slice(f.start, f.end))} (${f.kind})`;

export function waysStory(doc: WaysDoc): { says: Sentence }[] {
  const frames = doc.ways.map((way) => {
    if (!way.found) return { says: say`${way.about} This server has no model for it, so its line stays empty.` };
    if (!way.found.length) return { says: say`${way.about} ${way.many ? "They find" : "It finds"} nothing here.` };
    return { says: say`${way.about} ${way.many ? "They find" : "It finds"} ${listed(way.found.map((f) => named(doc, f)))}.` };
  });
  const rows = rowsOf(doc);
  const ran = doc.ways.filter((w) => w.found);
  const every = rows.filter((r) => r.by.filter(Boolean).length === ran.length).length;
  const rest = alone(doc);
  const last = say`${count(rows.length, "thing")} found, ${every === 0 ? "none" : every} of them by ${ran.length === 2 ? "both" : `all ${ran.length}`}.${rest ? ` And nobody marks ${quoted(rest.word)} when it stands on its own.` : ""}`;
  return ran.length > 1 ? [...frames, { says: last }] : frames;
}

const made = (doc: WaysDoc, row: Row, f: Found | null): string => (f ? `${f.kind}${f.start !== row.start || f.end !== row.end ? `, only ${quoted(doc.text.slice(f.start, f.end))}` : ""}` : "");

export const waysReads = (doc: WaysDoc, i: number): Sentence => {
  const row = rowsOf(doc)[i];
  return say`${quoted(doc.text.slice(row.start, row.end))}. ${doc.ways.map((w, k) => `${w.name}: ${w.found ? made(doc, row, row.by[k]) || "missed" : "no model"}`).join("; ")}.`;
};

/** The table: a row for each thing found, a column for each way. */
export const waysTable = (doc: WaysDoc): string[][] => rowsOf(doc).map((row) => [doc.text.slice(row.start, row.end), ...doc.ways.map((w, k) => (w.found ? made(doc, row, row.by[k]) || "missed" : "no model"))]);
