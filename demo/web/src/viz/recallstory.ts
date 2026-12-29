// What `run recall` tells: the sentences of a book searched with a
// query four times, by their float32 vectors, by int8 codes, by bits,
// and by bits with the first candidates rescored. The ten nearest by
// float32 are what the other searches are measured against. Here are the
// scores, the frames, the rows of the tables and every sentence the
// figure says; learn/runs/recall.ts draws them.

import { cosine } from "../vectors.js";
import { hamming, nearestFirst, placesIn, rescored, valuesOf, type Forms, type Ranges } from "./codes.js";
import { grouped } from "./scorestory.js";
import { say, type Sentence } from "./sentence.js";

/** How many sentences a search answers with. */
export const TOP = 10;

/** One query's search over every sentence, by each form. */
export interface Search {
  query: string;
  /** Each sentence's score: the cosine by float32 and by int8, and the bits that differ. */
  scores: { float32: Float64Array; int8: Float64Array; binary: Uint16Array };
  /** The sentences from the nearest on, and each one's place in that order, from 1. */
  order: { float32: number[]; int8: number[]; binary: number[] };
  place: { float32: Int32Array; int8: Int32Array; binary: Int32Array };
}

export interface RecallDoc {
  title: string;
  sentences: string[];
  dim: number;
  /** How many of the sentences the int8 ranges were calibrated on. */
  calibrated: number;
  searches: Search[];
}

/** Searches `texts` for each query. `forms` has the queries' rows first, then the texts'. */
export function searchesOf(queries: readonly string[], texts: number, forms: Forms, ranges: Ranges): Search[] {
  const q = queries.length;
  const values = forms.int8.map((codes) => valuesOf(codes, ranges));
  return queries.map((query, k) => {
    const each = <A extends { [i: number]: number }>(into: A, score: (row: number) => number): A => {
      for (let i = 0; i < texts; i++) into[i] = score(q + i);
      return into;
    };
    const scores = {
      float32: each(new Float64Array(texts), (row) => cosine(forms.float32[k], forms.float32[row])),
      int8: each(new Float64Array(texts), (row) => cosine(values[k], values[row])),
      binary: each(new Uint16Array(texts), (row) => hamming(forms.binary[k], forms.binary[row])),
    };
    const order = { float32: nearestFirst(scores.float32), int8: nearestFirst(scores.int8), binary: nearestFirst(scores.binary, true) };
    return { query, scores, order, place: { float32: placesIn(order.float32), int8: placesIn(order.int8), binary: placesIn(order.binary) } };
  });
}

/** How many sentences a search of this document answers with: ten, or all when there are fewer. */
export const topOf = (doc: RecallDoc): number => Math.min(TOP, doc.sentences.length);

/** The bytes a form takes: one vector's and the whole index's. */
export function sizes(doc: RecallDoc): { vector: Record<"float32" | "int8" | "binary", number>; index: Record<"float32" | "int8" | "binary", number> } {
  const vector = { float32: doc.dim * 4, int8: doc.dim, binary: Math.ceil(doc.dim / 8) };
  const n = doc.sentences.length;
  return { vector, index: { float32: vector.float32 * n, int8: vector.int8 * n, binary: vector.binary * n } };
}

/** The frames: a search by each form, then the candidates of the binary search, then those rescored. */
export const STEPS = ["float32", "int8", "binary", "candidates", "rescored"] as const;
export type Step = (typeof STEPS)[number];

/** The sentences in the order a frame has them. After rescoring there are only the candidates. */
export function orderAt(s: Search, step: Step, candidates: number): number[] {
  if (step === "float32" || step === "int8") return s.order[step];
  if (step === "rescored") return rescored(s.order.binary, candidates, s.scores.float32);
  return s.order.binary;
}

/** How many of the nearest by float32 a frame's search answers with, or has among its candidates. */
export function found(doc: RecallDoc, s: Search, step: Step, candidates: number): number {
  const top = topOf(doc);
  const from = step === "candidates" ? candidates : top;
  return orderAt(s, step, candidates)
    .slice(0, from)
    .filter((i) => s.place.float32[i] <= top).length;
}

/** One row of the list of results. */
export interface Hit {
  sentence: number;
  /** Its place in the float32 search, from 1. */
  place: number;
  /** Whether that is one of the ten the search should find. */
  wanted: boolean;
  /** Whether the frame's search takes it. Of the ten to find, some may not be among the candidates. */
  taken: boolean;
  /** What the frame's search says of it. */
  score: string;
}

/** The rows of a frame's list. The candidates' frame lists the ten that are wanted, in the order the binary search has them. */
export function hitsAt(doc: RecallDoc, s: Search, step: Step, candidates: number): Hit[] {
  const top = topOf(doc);
  const wanted = (i: number): boolean => s.place.float32[i] <= top;
  const rows = step === "candidates" ? s.order.binary.filter(wanted) : orderAt(s, step, candidates).slice(0, top);
  const score = (i: number): string => {
    if (step === "float32" || step === "rescored") return s.scores.float32[i].toFixed(3);
    if (step === "int8") return s.scores.int8[i].toFixed(3);
    return String(step === "binary" ? s.scores.binary[i] : s.place.binary[i]);
  };
  return rows.map((i) => ({ sentence: i, place: s.place.float32[i], wanted: wanted(i), taken: step !== "candidates" || s.place.binary[i] <= candidates, score: score(i) }));
}

/** What the scores of a frame's list are. */
export const SCORED: Record<Step, string> = {
  float32: "cosine",
  int8: "cosine by int8",
  binary: "bits that differ",
  candidates: "place by binary",
  rescored: "cosine",
};

const sentences = (n: number): string => `${grouped(n)} ${n === 1 ? "sentence" : "sentences"}`;

/** What a search finds when it finds everything it should. */
const same = (top: number): Sentence => (top === 1 ? say`the same sentence` : say`the same ${top} sentences`);

/** What the figure says of the candidates of the binary search. */
function candidatesSay(top: number, got: number, candidates: number): Sentence {
  const take = candidates > top ? say`The search now takes ${candidates} candidates instead of ${top}.` : say`The search takes only the ${candidates === 1 ? "candidate" : `${candidates} candidates`} it answers with.`;
  if (got < top) return say`${take} ${got} of the ${top} ${got === 1 ? "is" : "are"} among them.`;
  return top === 1 ? say`${take} It is the right one.` : say`${take} ${top === 2 ? "Both" : say`All ${top}`} are among them.`;
}

/** Whether the model found nothing to read in a query: its vector is all zeros, and so is every cosine. */
const empty = (s: Search): boolean => s.scores.float32.every((c) => c === 0);

/** What the figure says over a frame. */
export function saysAt(doc: RecallDoc, s: Search, step: Step, candidates: number): Sentence {
  const top = topOf(doc);
  const got = found(doc, s, step, candidates);
  const { index } = sizes(doc);
  switch (step) {
    case "float32":
      if (top === 1) return say`The float32 vector of 1 sentence takes ${grouped(index.float32)} bytes. The list has nothing but that sentence.`;
      return say`The float32 vectors of ${sentences(doc.sentences.length)} take ${grouped(index.float32)} bytes. ${empty(s) ? `Every cosine with this query is 0, so the list has the first ${top} sentences.` : `The list has the ${top} nearest to the query.`}`;
    case "int8":
      return say`As int8, each number takes one byte instead of four. The search ${got === top ? say`still finds ${same(top)}` : say`finds ${got} of the ${top}`}.`;
    case "binary":
      return say`As binary, each number takes one bit. Only the grin is left, and the search ${got === top ? say`still finds ${same(top)}` : say`finds ${got} of the ${top}`}.`;
    case "candidates":
      return candidatesSay(top, got, candidates);
    case "rescored":
      return say`Rescoring compares the ${candidates === 1 ? "1 candidate again by its float32 vector" : `${candidates} candidates again by their float32 vectors`}, and finds ${got === top ? same(top) : say`${got} of the ${top}`}.`;
  }
}

/** The longest the figure can say once the reader has moved the candidates to `most` or chosen another query: room is kept for it. */
export function saysLater(doc: RecallDoc, most: number): Sentence[] {
  const top = topOf(doc);
  return [say`Rescoring compares the ${most} candidates again by their float32 vectors, and finds ${same(top)}.`];
}

/** The smallest number of bytes, a power of two, with which the largest index is a picture of at most 1,500 squares. */
export function squareBytes(largest: number): number {
  let unit = 1;
  while (Math.ceil(largest / unit) > 1500) unit *= 2;
  return unit;
}

/** How many squares of the picture each index is, and how many the rescored candidates' float32 vectors are. */
export interface Squares {
  unit: number;
  index: Record<"float32" | "int8" | "binary", number>;
  read(candidates: number): number;
}

export function squaresOf(doc: RecallDoc): Squares {
  const { vector, index } = sizes(doc);
  const unit = squareBytes(index.float32);
  const squares = (bytes: number): number => Math.ceil(bytes / unit);
  return { unit, index: { float32: squares(index.float32), int8: squares(index.int8), binary: squares(index.binary) }, read: (candidates) => squares(candidates * vector.float32) };
}

/** How many squares a frame has in colour: the bytes that its search reads. In a short text the bits and the candidates' vectors are more than the float32 index, and the picture is whole again. */
export function colouredAt({ index, read }: Squares, step: Step, candidates: number): number {
  if (step === "float32" || step === "int8") return index[step];
  return step === "rescored" ? Math.min(index.float32, index.binary + read(candidates)) : index.binary;
}

/** One row of the board beside the picture: what a search reads, and what it finds. */
export interface BoardRow {
  step: Exclude<Step, "candidates">;
  name: string;
  bytes: string;
  found: string;
}

export function board(doc: RecallDoc, s: Search, candidates: number): BoardRow[] {
  const { index, vector } = sizes(doc);
  const top = topOf(doc);
  const row = (step: BoardRow["step"], name: string, bytes: string): BoardRow => ({ step, name, bytes, found: `finds ${found(doc, s, step, candidates)} of ${top}` });
  return [
    row("float32", "float32", grouped(index.float32)),
    row("int8", "int8", grouped(index.int8)),
    row("binary", "binary", grouped(index.binary)),
    row("rescored", "rescored", `+ ${grouped(Math.min(candidates, doc.sentences.length) * vector.float32)}`),
  ];
}

/** Recall: the found among the wanted, with two decimals. Half a hundredth is rounded up, as in the Rust program. */
const recall = (of: readonly number[], top: number): string => (Math.round((100 * of.reduce((a, b) => a + b, 0)) / (of.length * top)) / 100).toFixed(2);

/** The table of recalls: one row for each query, then the average of several. */
export function recallRows(doc: RecallDoc, candidates: number): { rows: string[][]; average: string[] | null } {
  const top = topOf(doc);
  const steps = ["int8", "binary", "rescored"] as const;
  const counts = doc.searches.map((s) => steps.map((step) => found(doc, s, step, candidates)));
  return {
    rows: doc.searches.map((s, k) => [s.query, ...counts[k].map((n) => recall([n], top))]),
    average: counts.length > 1 ? ["average", ...steps.map((_, j) => recall(counts.map((c) => c[j]), top))] : null,
  };
}

/** The table of one query's nearest sentences by float32, with where the other two searches have them. */
export function nearestRows(doc: RecallDoc, s: Search): string[][] {
  return s.order.float32.slice(0, topOf(doc)).map((i, k) => [String(k + 1), oneLine(doc.sentences[i]), s.scores.float32[i].toFixed(3), grouped(s.place.int8[i]), String(s.scores.binary[i]), grouped(s.place.binary[i])]);
}

/** A sentence on one line, as a list shows it: its line breaks are spaces. */
export const oneLine = (text: string): string => text.replace(/\s+/gu, " ").trim();

/** The start of a sentence, for a line that has no room for all of it. */
export function start(text: string, most = 72): string {
  const all = [...oneLine(text)];
  if (all.length <= most) return all.join("");
  const cut = all.slice(0, most - 1).join("");
  // Between two words, where there is a space to end at.
  const at = cut.lastIndexOf(" ");
  return `${at > most / 2 ? cut.slice(0, at) : cut}…`;
}

/** What the reading line says of a sentence: its place and its score in each of the three searches. */
export function readsAt(doc: RecallDoc, s: Search, i: number): Sentence {
  const place = (n: number): string => `place ${grouped(n)}`;
  return say`${start(doc.sentences[i])} Its cosine is ${s.scores.float32[i].toFixed(3)}, ${place(s.place.float32[i])} by float32. By int8 it is ${s.scores.int8[i].toFixed(3)}, ${place(s.place.int8[i])}. ${s.scores.binary[i]} of ${doc.dim} bits differ, ${place(s.place.binary[i])} by binary.`;
}

/** What the line over the figure says of queries in which the model found nothing to read. */
function unread(of: readonly Search[]): string {
  if (!of.length) return "";
  if (of.length > 1) return ` The model found nothing to read in ${of.length} of the queries: their vectors are all zeros, and so are their cosines.`;
  return ` The model found nothing to read in the query “${start(of[0].query)}”: its vector is all zeros, and so are its cosines.`;
}

/** The line over the figure. */
export function note(doc: RecallDoc, model: string, where: string): string {
  const queries = doc.searches.length;
  const ranges = doc.calibrated >= doc.sentences.length ? "all the sentences" : sentences(doc.calibrated);
  return `${doc.title} and ${queries} ${queries === 1 ? "query" : "queries"}, as vectors of ${doc.dim} dimensions from ${model}${where ? ` on ${where}` : ""}. The int8 ranges come from ${ranges}.${unread(doc.searches.filter(empty))}`;
}
