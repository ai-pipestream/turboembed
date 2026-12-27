// What `run trips` says and plays: the round trips of the same sentence
// to several served copies of a model, a number of rounds in which every
// copy has its turn. One round trip says little, since the same
// trip can vary, so the figure has all of them, their medians, and how often
// a copy was back before the first one. The frames are data;
// learn/trainlanes.ts draws them.

import { words } from "./piinames.js";
import { code, say, type Sentence } from "./sentence.js";
import { together } from "./tierstory.js";
import { roughly } from "./watch.js";

/** One served name and its round trips, one for each round, in milliseconds. */
export interface Runner {
  name: string;
  /** What it runs on and the type it computes in: `CPU` and `int8`. */
  on: string;
  type: string;
  ms: readonly number[];
}

export interface TripDoc {
  /** The first of them is the one the others are compared with. */
  copies: readonly Runner[];
}

/** A round trip: `0.31 ms`, `1.6 ms`, `24 ms`. */
export const tripOf = (ms: number): string => `${ms.toFixed(ms < 0.995 ? 2 : ms < 9.95 ? 1 : 0)} ms`;

/**
 * A round trip from two readings of a clock. Such a difference has a rest
 * from its binary digits, 1.5999999940395355 for 1.6, and with it two trips
 * of the same length would count as different.
 */
export const clocked = (ms: number): number => Math.round(ms * 1000) / 1000;

/** A round trip that was measured. A clock that counts in steps has 0 for a trip shorter than one step, and the shortest time above 0 in the run is a step or more. */
export function measured({ copies }: TripDoc, ms: number): string {
  if (ms > 0) return tripOf(ms);
  const least = Math.min(...copies.flatMap((c) => c.ms.filter((other) => other > 0)));
  return Number.isFinite(least) ? `under ${tripOf(least)}` : "0 ms";
}

/** The middle of `ms`: the average of the middle pair for an even count. */
export function median(ms: readonly number[]): number {
  const all = [...ms].sort((a, b) => a - b);
  const half = all.length >> 1;
  return all.length % 2 ? all[half] : (all[half - 1] + all[half]) / 2;
}

/** How likely a coin tossed `n` times lands as one-sidedly as `k` heads, or more so, on either side: the sign test. */
export function chance(n: number, k: number): number {
  let [ways, sum] = [1, 0];
  for (let i = 0; i <= Math.min(k, n - k); i++) {
    sum += ways;
    ways = (ways * (n - i)) / (i + 1);
  }
  return Math.min(1, (2 * sum) / 2 ** n);
}

/** The cutoff for the two-sided sign test on rounds with a winner. */
const SURE = 0.05;

/** In how many rounds a copy was back before the first one, after it, and in the same time. */
export interface Versus {
  before: number;
  after: number;
  same: number;
  /** Whether that is more than a tossed coin does. */
  sure: boolean;
}

export function versus({ copies }: TripDoc, copy: number): Versus {
  const [first, other] = [copies[0].ms, copies[copy].ms];
  const before = other.filter((ms, i) => ms < first[i]).length;
  const after = other.filter((ms, i) => ms > first[i]).length;
  return { before, after, same: other.length - before - after, sure: before + after > 0 && chance(before + after, before) <= SURE };
}

/** The scale the round trips are drawn on, in milliseconds from 0. A trip beyond its end is drawn at the end, with its time beside it. */
export interface Axis {
  end: number;
  ticks: number[];
}

/** One late train must not press all the others together, so the scale ends at two and a half times the longest median when a trip took longer. */
export function axisOf({ copies }: TripDoc): Axis {
  const most = Math.max(...copies.flatMap((c) => c.ms));
  const reach = Math.min(most, 2.5 * Math.max(...copies.map((c) => median(c.ms))));
  if (!(reach > 0)) return { end: 1, ticks: [0, 1] };
  const unit = 10 ** Math.floor(Math.log10(reach / 4));
  const step = [1, 2, 5, 10].map((s) => s * unit).find((s) => reach / s <= 5) ?? 10 * unit;
  const count = Math.ceil(reach / step - 1e-9);
  return { end: count * step, ticks: Array.from({ length: count + 1 }, (_, i) => Number((i * step).toPrecision(6))) };
}

/**
 * How far up or down from the middle of its row each dot stands, in
 * dots, so that none hides another. `at` are their places along the row,
 * in dots. They come down one after another, so the first is in the middle.
 */
export function piled(at: readonly number[]): number[] {
  const out: number[] = [];
  for (const [i, here] of at.entries()) {
    let up = 0;
    while (out.some((other, k) => k < i && Math.hypot(at[k] - here, other - up) < 0.98)) up = up > 0 ? -up : -up + 0.5;
    out.push(up);
  }
  return out;
}

/** What a frame shows: the trains before they leave, the first round, all the rounds, the medians, and one copy against the first. */
export type Stage = "start" | "race" | "rest" | "median" | "versus";

export interface Frame {
  stage: Stage;
  /** The copy that a `versus` frame compares with the first one. */
  copy?: number;
  says: Sentence;
}

/** How long the slowest train of the first round is on its way, on the page. */
export const RACE_MS = 2600;

const rounds = (doc: TripDoc): number => doc.copies[0].ms.length;

/** What a comparison comes to, `x was back before y in 11 of 20 rounds`, which squares of its row those are, and whether that says anything. */
function compared(doc: TripDoc, copy: number): Sentence {
  const { before, after, same, sure } = versus(doc, copy);
  const [first, other, n] = [code(doc.copies[0].name), code(doc.copies[copy].name), rounds(doc)];
  if (same === n) return say`${other} and ${first} took the same time in all ${String(n)} rounds, as far as this browser's clock can tell. No round had a winner.`;
  const late = sure && after > before;
  const [k, side] = late ? [after, "after"] : [before, "before"];
  const often = k === n ? `all ${n} rounds` : `${k} of ${n} rounds${k ? `, the ${late ? "empty" : "filled"} squares` : ""}`;
  const ties = same ? `, and in ${words(same)} they took the same time. The sign test counts ${n - same} ${n - same === 1 ? "round" : "rounds"}` : "";
  const coin = sure ? "A tossed coin hardly ever does that." : "A tossed coin can do that too, so these round trips don't tell the two copies apart.";
  return say`${other} was back ${side} ${first} in ${often}${ties}. ${coin}`;
}

export function story(doc: TripDoc): Frame[] {
  const { copies } = doc;
  const n = rounds(doc);
  const slowest = Math.max(...copies.map((c) => c.ms[0]));
  const back = together(copies.map((c, i) => say`${code(c.name)} ${i ? "" : "is back "}after ${measured(doc, c.ms[0])}`));
  return [
    { stage: "start", says: ["A train is one call: it takes the sentence to the server and brings the vector back."] },
    { stage: "race", says: say`Round 1${slowest > 0 && slowest < RACE_MS / 2 ? `, slowed down about ${roughly(RACE_MS / slowest)} times` : ""}: ${back}.` },
    ...(n > 1 ? [{ stage: "rest" as const, says: say`Then ${words(n - 1)} more ${n === 2 ? "round" : "rounds"}. Each round trip is a dot, and the further right it is, the longer the trip took.` }] : []),
    { stage: "median", says: ["The bar marks the median. Sort the times and take the middle one, or average the middle pair."] },
    ...copies.slice(1).map((_, i) => ({ stage: "versus" as const, copy: i + 1, says: compared(doc, i + 1) })),
  ];
}

/** What a reader can point at: a copy, or one round of all of them. */
export type Focus = { copy: number } | { round: number };

/** What the reading line says of it. */
export function reads(doc: TripDoc, focus: Focus): Sentence {
  const { copies } = doc;
  if ("copy" in focus) {
    const c = copies[focus.copy];
    const [short, long] = [Math.min(...c.ms), Math.max(...c.ms)];
    return say`${code(c.name)} runs on the ${c.on} and computes in ${c.type}. Its round trips took from ${measured(doc, short)} to ${measured(doc, long)}, and the longest was in round ${String(c.ms.indexOf(long) + 1)}.`;
  }
  const { round } = focus;
  const order = copies.map((_, i) => i).sort((a, b) => copies[a].ms[round] - copies[b].ms[round] || a - b);
  return say`Round ${String(round + 1)}: ${together(order.map((i) => say`${code(copies[i].name)} took ${measured(doc, copies[i].ms[round])}`))}.`;
}

export const HEADINGS = ["copy", "median", "shortest", "longest"] as const;

/** The cells of a copy's row after its name, the last of them how often it was back before the first copy. */
export function cells(doc: TripDoc, copy: number): string[] {
  const { ms } = doc.copies[copy];
  return [median(ms), Math.min(...ms), Math.max(...ms)].map((t) => measured(doc, t)).concat(copy ? `${versus(doc, copy).before} of ${rounds(doc)}` : "");
}
