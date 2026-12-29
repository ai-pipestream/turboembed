// What `run tiers` says and plays: one sentence that several served
// copies of a model turn into vectors, and the angle between each of
// those and the first copy's, which a watch shows (viz/watch.ts). A
// second sentence is there to compare that with. The frames are data;
// learn/watchrow.ts draws them.

import { words } from "./piinames.js";
import { code, say, type Sentence } from "./sentence.js";
import { apart, cosineOf, counting, degreesOf, largestGap, timesOf, type Apart } from "./watch.js";

/** One served name, what the server says of it, and what it answered. */
export interface Copy {
  name: string;
  /** What it runs on and the type it computes in: `CPU` and `int8`. */
  on: string;
  type: string;
  /** Its vectors for the two sentences. */
  vectors: readonly [readonly number[], readonly number[]];
}

export interface TierDoc {
  /** The two sentences. */
  texts: readonly [string, string];
  /** The served names, the first of which the others are compared with. */
  copies: readonly Copy[];
  /** Whether they are one bundle under several names. */
  same: boolean;
}

/** One line of the table: a copy with the first sentence, against the first copy, or with the second, against its own vector for the first. */
export interface Line {
  copy: number;
  second: boolean;
  apart: Apart;
}

/** What a reader can point at. */
export type Focus = Pick<Line, "copy" | "second">;

/** The lines of the table: every copy with the first sentence, then every copy with the second. */
export function linesOf(doc: TierDoc): Line[] {
  const [first] = doc.copies;
  return [
    ...doc.copies.map((c, copy) => ({ copy, second: false, apart: apart(first.vectors[0], c.vectors[0]) })),
    ...doc.copies.map((c, copy) => ({ copy, second: true, apart: apart(c.vectors[0], c.vectors[1]) })),
  ];
}

/** The lines that have a watch: every copy with the first sentence, and the first copy with the second. */
export const watchesOf = (doc: TierDoc): Line[] => linesOf(doc).slice(0, doc.copies.length + 1);

export interface Frame {
  /** How many watches show their angle, from the left. */
  set: number;
  /** The watches the frame is about. */
  on: number[];
  says: Sentence;
}

/** Below this many degrees nobody sees even the small hand move. */
const SEEN = 0.01;
/** At this many degrees the small hand has gone round once, and it no longer shows how large the angle is. */
const ROUND = 6;

/** Sentences or names in a row, the last two joined by "and". */
export const together = (all: readonly Sentence[]): Sentence => all.reduce<Sentence>((so, one, i) => (i === 0 ? one : say`${so}${i === all.length - 1 ? " and " : ", "}${one}`), []);

/** What a frame says of a copy whose vector is `degrees` from the first one's. */
function copySays(name: string, degrees: number): Sentence {
  if (degrees === 0) return say`${code(name)} gives the same vector, number for number. Its watch stays at 12.`;
  const far = say`The vector from ${code(name)} is ${degreesOf(degrees)} away from the first`;
  if (degrees < SEEN) return say`${far}, far too little to move a hand.`;
  return degrees < ROUND ? say`${far}. Look at the small dial, where the hand turns 60 times as far.` : say`${far}.`;
}

/** The last frame: the copy that is furthest off, beside the two sentences. */
function end(watches: readonly Line[]): Sentence {
  const two = watches[watches.length - 1].apart.degrees;
  const most = Math.max(...watches.slice(1, -1).map((w) => w.apart.degrees));
  const only = watches.length === 3;
  const copies = most === 0 ? "The copies give the same vector." : only ? `The two copies are ${degreesOf(most)} apart.` : `No copy is more than ${degreesOf(most)} from the first.`;
  if (two === 0) return [`${copies} The two sentences give the same vector.`];
  const pair = `The two sentences are ${degreesOf(two)} apart`;
  if (most === 0) return [`${copies} ${pair}.`];
  return [two > most ? `${copies} ${pair}, ${timesOf(two, most)} times as far.` : `${copies} ${pair}, which is less.`];
}

/** The frames: the sentence on its way, each copy's vector in turn, the second sentence, and the two distances side by side. */
export function story(doc: TierDoc): Frame[] {
  const watches = watchesOf(doc);
  const [first, ...others] = doc.copies;
  const n = doc.copies.length;
  const two = watches[n].apart.degrees;
  return [
    { set: 0, on: doc.copies.map((_, i) => i), says: say`The first sentence goes to ${words(n)} ${doc.same ? "copies of one model" : "models"}, and each answers with a vector.` },
    { set: 1, on: [0], says: say`The first vector comes from ${code(first.name)}. Its direction is 12 o'clock.` },
    ...others.map((c, i) => ({ set: i + 2, on: [i + 1], says: copySays(c.name, watches[i + 1].apart.degrees) })),
    {
      set: n + 1,
      on: [n],
      says:
        two === 0
          ? say`Now the second sentence. ${code(first.name)} gives it the same vector as the first.`
          : say`Now the second sentence. Its vector from ${code(first.name)} is ${degreesOf(two)} away from the first.`,
    },
    { set: n + 1, on: watches.map((_, i) => i), says: end(watches) },
  ];
}

/** What the reading line says of a line of the table, or of its watch. */
export function reads(doc: TierDoc, { copy, second }: Focus): Sentence {
  const [first, c] = [doc.copies[0], doc.copies[copy]];
  const lines = linesOf(doc);
  if (second) return say`The cosine of the two sentences is ${together(lines.slice(doc.copies.length).map((l) => say`${cosineOf(l.apart.cosine)} with ${code(doc.copies[l.copy].name)}`))}.`;
  const runs = say`${code(c.name)} runs on the ${c.on} and computes in ${c.type}.`;
  if (copy === 0) return say`${runs} Its vector for the first sentence is 12 o'clock on every watch.`;
  const gap = largestGap(first.vectors[0], c.vectors[0]);
  if (gap === 0) return say`${runs} Its vector has the same ${c.vectors[0].length} numbers as the first one.`;
  return say`${runs} The cosine between its vector and the first one is ${cosineOf(lines[copy].apart.cosine)}, and none of its ${c.vectors[0].length} numbers is off by more than ${counting(gap)}.`;
}

export const HEADINGS = ["copy", "cosine", "angle"] as const;

/** The cells of a line after its name. */
export const cells = ({ apart: { cosine, degrees } }: Line): string[] => [cosineOf(cosine), degreesOf(degrees)];

/** What each half of the table compares. */
export function groups(doc: TierDoc): [Sentence, Sentence] {
  return [say`The first sentence: each copy against ${code(doc.copies[0].name)}`, ["The second sentence against the first, both from the same copy"]];
}

/**
 * The words in which two sentences differ: what is left of each when the
 * words that both start with and the words that both end with are taken
 * away. Offsets count UTF-16 units; an empty place is where the other
 * sentence has words that this one lacks.
 */
export function differs(a: string, b: string): [{ start: number; end: number }, { start: number; end: number }] {
  const split = (text: string): { start: number; end: number; word: string }[] => [...text.matchAll(/[\p{L}\p{M}\p{N}]+|[^\s\p{L}\p{M}\p{N}]/gu)].map((m) => ({ start: m.index, end: m.index + m[0].length, word: m[0] }));
  const [x, y] = [split(a), split(b)];
  let head = 0;
  while (head < x.length && head < y.length && x[head].word === y[head].word) head++;
  let tail = 0;
  while (tail < x.length - head && tail < y.length - head && x[x.length - 1 - tail].word === y[y.length - 1 - tail].word) tail++;
  const place = (all: typeof x, text: string): { start: number; end: number } => {
    const [first, last] = [all[head], all[all.length - 1 - tail]];
    if (all.length > head + tail) return { start: first.start, end: last.end };
    const at = first?.start ?? text.length;
    return { start: at, end: at };
  };
  return [place(x, a), place(y, b)];
}

