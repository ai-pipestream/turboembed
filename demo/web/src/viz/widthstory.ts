// What `run widths` tells: one question and its passages ranked four
// times, with one setting changed each time. Here are the frames, the
// reading line and the table; learn/ranklist.ts draws the list and
// learn/widthstrip.ts the three settings over it.

import { short } from "./blocktree.js";
import { fixed, firsts, lead, orderOf, placesOf, shareOf, type RankFrame } from "./rankrow.js";
import { listed, quoted, say, type Sentence } from "./sentence.js";

/** The four settings, in the order they are told and shown in the table. */
export const SETTINGS = ["Plain 768", "Prompt 768", "Prompt 256", "Mean 768"] as const;

export interface WidthDoc {
  query: string;
  /** What the server puts in front of the question. */
  prefix: string;
  docs: readonly string[];
  /** The cosine of each passage to the question, by setting. */
  columns: readonly (readonly number[])[];
}

/** What a frame has of each setting: the prompt or not, how many numbers are kept, and whether the tokens are averaged. */
export const PLAN = [
  { prompt: false, width: 768, mean: false },
  { prompt: true, width: 768, mean: false },
  { prompt: true, width: 256, mean: false },
  { prompt: true, width: 768, mean: true },
] as const;

const f4 = (v: number): string => fixed(v, 4);
const name = (doc: WidthDoc, i: number): string => quoted(short(doc.docs[i], 48));

/** How a ranking begins: who is first and by how much, or who shares the first place. */
function top(doc: WidthDoc, k: number, still: boolean): Sentence {
  const [col, tops] = [doc.columns[k], firsts(doc.columns[k])];
  if (tops.length > 1) return say`${listed(tops.map((i) => name(doc, i)))} tie for first with ${f4(col[tops[0]])}.`;
  const ahead = lead(col);
  return say`${name(doc, tops[0])} ${still ? "still comes" : "comes"} first with ${f4(col[tops[0]])}${ahead === null ? "" : `, ${f4(ahead)} ahead of the next`}.`;
}

/** The two cosines that changed the order: the new first's, and that of the one it passed. */
function passed(doc: WidthDoc, from: number, to: number): Sentence {
  const [was, now] = [firsts(doc.columns[from]), firsts(doc.columns[to])];
  if (was.length > 1 || now.length > 1 || was[0] === now[0]) return say``;
  const went = (i: number) => `from ${f4(doc.columns[from][i])} to ${f4(doc.columns[to][i])}`;
  const fell = (i: number) => doc.columns[from][i] - doc.columns[to][i];
  // The first can win with a lower score than it had: what counts is that the other one lost more.
  if (fell(now[0]) > 0 && fell(was[0]) > fell(now[0])) return say` Its cosine fell, ${went(now[0])}. But ${name(doc, was[0])} fell further, ${went(was[0])}.`;
  return say` Its cosine went ${went(now[0])}, and ${name(doc, was[0])} went ${went(was[0])}.`;
}

const same = (doc: WidthDoc, a: number, b: number): boolean => firsts(doc.columns[a]).join() === firsts(doc.columns[b]).join();

export function widthStory(doc: WidthDoc): RankFrame[] {
  const says = [
    say`The question goes to the model as you wrote it. ${top(doc, 0, false)}`,
    say`Now the server puts the model's prompt in front of the question. The passages stay as they were. ${top(doc, 1, same(doc, 0, 1))}${passed(doc, 0, 1)}`,
    say`Keep the first 256 of the 768 numbers and scale what is left to length 1 again. ${top(doc, 2, same(doc, 1, 2))}`,
    say`Back to 768 numbers. This time each vector is the average over every token, not the one at the front. ${top(doc, 3, same(doc, 2, 3))}`,
  ];
  // The first of any frame is told all the way through, so the eye has the same few rows to follow.
  const told = new Set(doc.columns.flatMap(firsts));
  return says.map((sentence, k) => {
    const [col, places] = [doc.columns[k], placesOf(doc.columns[k])];
    return {
      says: sentence,
      rows: orderOf(col).map((i) => ({
        key: i,
        place: String(places[i]),
        words: [{ text: doc.docs[i] }],
        note: k === 0 ? "" : moved(placesOf(doc.columns[k - 1])[i], places[i]),
        bar: [{ share: shareOf(col[i], 1), hue: 0 }],
        score: f4(col[i]),
        told: told.size < doc.docs.length && told.has(i),
      })),
    };
  });
}

/** What the line under a passage says of its place since the setting before. */
export function moved(was: number, now: number): string {
  if (was === now) return "";
  return now < was ? `up from place ${was}` : `down from place ${was}`;
}

/** What the reading line says of a passage. */
export function widthReads(doc: WidthDoc, i: number): Sentence {
  const at = SETTINGS.map((label, k) => `${label} ${f4(doc.columns[k][i])}, place ${placesOf(doc.columns[k])[i]}`);
  return say`${name(doc, i)}: ${at.join("; ")}.`;
}

/** The table: each passage with its cosine and its place by setting, in the order they were sent. */
export const widthRows = (doc: WidthDoc): { key: number; cells: string[] }[] =>
  doc.docs.map((text, i) => ({ key: i, cells: [text, ...doc.columns.map((col) => `${f4(col[i])} (#${placesOf(col)[i]})`)] }));
