// What `run pooled` tells: chunks embedded each by itself, then all read
// in one window and cut after that. The frames of the window and of its
// pairs are here, and those of two rankings for a block with a question;
// learn/windowview.ts and learn/ranklist.ts draw them.

import { short } from "./blocktree.js";
import { fixed, firsts, orderOf, placesOf, shareOf, type RankFrame } from "./rankrow.js";
import { count, quoted, say, type Sentence } from "./sentence.js";
import { moved } from "./widthstory.js";

export interface Pair {
  a: number;
  b: number;
  together: number;
  apart: number;
}

export interface WindowChunk {
  text: string;
  /** The model's pieces of the chunk, as the text spells them. */
  pieces: readonly string[];
}

export interface PooledDoc {
  chunks: readonly WindowChunk[];
  /** The pieces of the whole window. */
  pieces: number;
  pairs: readonly Pair[];
}

/** What the picture shows: each chunk by itself, one window, the cuts and their averages, the pair compared. */
export type Stage = "apart" | "window" | "cut" | "pair";

export interface WindowFrame {
  says: Sentence;
  stage: Stage;
  /** The pair the frame is about, as its place in `pairs`, or null. */
  pair: number | null;
}

const f4 = (v: number): string => fixed(v, 4);
const both = (p: Pair): string => `Chunks ${p.a + 1} and ${p.b + 1}`;

/** The pair the story follows: the first with the same text twice, or the one whose cosine changes the most. */
export function followed(doc: PooledDoc): { pair: number; twins: boolean } {
  const twin = doc.pairs.findIndex((p) => doc.chunks[p.a].text === doc.chunks[p.b].text);
  if (twin >= 0) return { pair: twin, twins: true };
  const by = doc.pairs.map((p) => Math.abs(p.together - p.apart));
  return { pair: by.indexOf(Math.max(...by)), twins: false };
}

export function windowStory(doc: PooledDoc): WindowFrame[] {
  const { pair, twins } = followed(doc);
  const p = doc.pairs[pair];
  const far = doc.pairs.reduce((low, x) => (x.apart < low.apart ? x : low));
  const closer = doc.pairs.filter((x) => x.together > x.apart).length;
  const one = twins
    ? say`Apart: each chunk goes to the model as a text of its own. ${both(p)} have the same words, so the model does the same work twice and gives the same vector twice. Their cosine is ${f4(p.apart)}.`
    : say`Apart: each chunk goes to the model as a text of its own. ${both(p)} have a cosine of ${f4(p.apart)}.`;
  const four = twins
    ? say`${both(p)} still have the same words, but not the same neighbours or the same place in the window. Their cosine is ${f4(p.together)} now.`
    : say`${both(p)} went from ${f4(p.apart)} to ${f4(p.together)}. No other pair changed more.`;
  const five = say`The window rubs off on everybody. ${closer === doc.pairs.length ? "Every pair is" : `${closer} of the ${count(doc.pairs.length, "pair")} are`} closer than apart: chunks ${far.a + 1} and ${far.b + 1} go from ${f4(far.apart)} to ${f4(far.together)}. Compare a score only with others made the same way.`;
  return [
    { says: one, stage: "apart", pair },
    { says: say`Together: the model reads all ${doc.pieces} pieces in one window. While it reads, any piece can look at any other, across the full stops.`, stage: "window", pair: null },
    { says: say`Only now come the cuts. The vector of a chunk is the average of the pieces between two cuts, so one pass gives ${count(doc.chunks.length, "vector")}.`, stage: "cut", pair: null },
    { says: four, stage: "pair", pair },
    { says: five, stage: "pair", pair: doc.pairs.indexOf(far) },
  ];
}

export const pairReads = (doc: PooledDoc, i: number): Sentence => {
  const p = doc.pairs[i];
  return say`${both(p)}, ${quoted(short(doc.chunks[p.a].text, 50))} and ${quoted(short(doc.chunks[p.b].text, 50))}: ${f4(p.apart)} apart, ${f4(p.together)} together.`;
};
export const chunkReads = (doc: PooledDoc, i: number): Sentence => say`Chunk ${i + 1}, ${quoted(short(doc.chunks[i].text, 80))}, is ${count(doc.chunks[i].pieces.length, "piece")}. Its vector is their average.`;
export const pairRows = (doc: PooledDoc): string[][] => doc.pairs.map((p) => [`${p.a + 1} and ${p.b + 1}`, f4(p.apart), f4(p.together)]);

/** The chunks of a text ranked against a question, with the vectors of both ways. */
export interface AskedDoc {
  query: string;
  chunks: readonly string[];
  apart: readonly number[];
  together: readonly number[];
}

export function askedStory(doc: AskedDoc): RankFrame[] {
  const name = (i: number): string => quoted(short(doc.chunks[i], 60));
  const [was, now] = [firsts(doc.apart)[0], firsts(doc.together)[0]];
  const [before, after] = [placesOf(doc.apart), placesOf(doc.together)];
  const two = was === now
    ? say`Now the same chunks from one pass over the whole text. ${name(now)} still comes first, with ${f4(doc.together[now])}.`
    : say`Now the same chunks from one pass over the whole text. ${name(now)} comes up from place ${before[now]} to first with ${f4(doc.together[now])}, and ${name(was)} has ${f4(doc.together[was])}.`;
  const rows = (scores: readonly number[], places: readonly number[], old: readonly number[] | null) =>
    orderOf(scores).map((i) => ({ key: i, place: String(places[i]), words: [{ text: doc.chunks[i] }], note: old ? moved(old[i], places[i]) : "", bar: [{ share: shareOf(scores[i], 1), hue: 0 }], score: f4(scores[i]), told: was !== now && (i === was || i === now) }));
  return [
    { says: say`Each chunk was embedded by itself, as if nothing stood around it. ${name(was)} comes first with ${f4(doc.apart[was])}.`, rows: rows(doc.apart, before, null) },
    { says: two, rows: rows(doc.together, after, before) },
  ];
}

export const askedReads = (doc: AskedDoc, i: number): Sentence => say`Chunk ${i + 1}, ${quoted(short(doc.chunks[i], 80))}: ${f4(doc.apart[i])} and place ${placesOf(doc.apart)[i]} apart, ${f4(doc.together[i])} and place ${placesOf(doc.together)[i]} together.`;
export const askedRows = (doc: AskedDoc): { key: number; cells: string[] }[] => doc.chunks.map((text, i) => ({ key: i, cells: [text, ...[doc.apart, doc.together].map((s) => `${f4(s[i])} (#${placesOf(s)[i]})`)] }));
