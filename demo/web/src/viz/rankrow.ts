// One row of a ranked list whose rows change places while a figure is
// told (learn/ranklist.ts draws it): the lessons on widths, single pass
// vectors, sparse terms, search and answers all tell a ranking this way.

import type { Sentence } from "./sentence.js";

/** A piece of a row's text; `mark` lights it. */
export interface Words {
  text: string;
  mark?: boolean;
}

/** One stretch of a row's bar: its share of the whole bar, from 0 to 1, and its hue. */
export interface Stretch {
  share: number;
  hue: number;
}

export interface RankRow {
  /** What the row stands for, the same in every frame. */
  key: number;
  /** Its place, or nothing while the list has no ranking yet. */
  place: string;
  /** A name that stands before the text, such as a document's. */
  tag?: string;
  words: readonly Words[];
  /** The line under the text. It keeps its room when it is empty. */
  note: string;
  bar: readonly Stretch[];
  score: string;
  /** The story is about this row. */
  told?: boolean;
}

export interface RankFrame {
  says: Sentence;
  rows: readonly RankRow[];
}

/** The place of each score: one more than how many are higher, so equal scores share a place. */
export const placesOf = (scores: readonly number[]): number[] => scores.map((s) => 1 + scores.filter((o) => o > s).length);

/** The scores' indices from the highest down; equal ones stay in the order they came. */
export const orderOf = (scores: readonly number[]): number[] => scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b);

/** Every index whose score is the highest. */
export function firsts(scores: readonly number[]): number[] {
  const top = Math.max(...scores);
  return scores.flatMap((s, i) => (s === top ? [i] : []));
}

/** How far the first is ahead of the next lower score, from the scores before any rounding; null when nothing is lower. */
export function lead(scores: readonly number[]): number | null {
  const top = Math.max(...scores);
  const lower = scores.filter((s) => s < top);
  return lower.length ? top - Math.max(...lower) : null;
}

/** A length of a bar out of `full`, held to the bar. */
export const shareOf = (value: number, full: number): number => (full > 0 ? Math.min(1, Math.max(0, value / full)) : 0);

/** `v` with `digits` places after the point, and no minus sign before a zero. */
export const fixed = (v: number, digits: number): string => (Number(v.toFixed(digits)) === 0 ? 0 : v).toFixed(digits);

/** Every row key that can be pointed at, in the animated list or in the table under it. */
export const readingKeys = (frames: readonly RankFrame[], rows: readonly { key: number }[]): number[] => [
  ...new Set([...frames.flatMap((f) => f.rows.map((r) => r.key)), ...rows.map((r) => r.key)]),
];
