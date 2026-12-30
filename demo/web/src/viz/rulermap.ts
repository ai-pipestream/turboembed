// Where everything stands on the ruler of one dimension: the values of
// the calibration sentences as dots, the range between the lowest and
// the highest, the value of the vector's own text, and a close-up of the
// seven steps around it. Lengths are in CSS pixels, for a ruler of any
// width. learn/quantview.ts draws it.

import { single, STEPS, type Dimension } from "./quantstory.js";

/** The room at each end of the ruler, on a wide page and on a narrow one. */
const MARGIN = 46;
const NARROW = 41;

/** How many steps the close-up has. */
export const CLOSE = 7;

/** One part of the close-up: a step with its code, or all that is past an end of the range, which has that end's code. */
export interface Cell {
  x: number;
  w: number;
  code: number;
  kind: "step" | "below" | "above";
}

export interface RulerMap {
  /** Where a value stands. */
  x(v: number): number;
  low: number;
  high: number;
  value: number;
  /** Where zero stands, or null when it is not on the ruler. */
  zero: number | null;
  /** The part of the ruler that the close-up shows. */
  window: { from: number; to: number };
  cells: Cell[];
  /** Where the value and the value read back stand in the close-up; the value has no place there when it is outside the range. */
  dot: number | null;
  ring: number | null;
}

export function rulerMap(d: Dimension, width: number): RulerMap {
  const margin = width < 480 ? NARROW : MARGIN;
  const [from, to] = [Math.min(d.low, d.value), Math.max(d.high, d.value)];
  const span = to - from || 1;
  const x = (v: number): number => margin + ((v - from) / span) * (width - 2 * margin);
  const ends = { x, low: x(d.low), high: x(d.high), value: x(d.value), zero: from <= 0 && to >= 0 ? x(0) : null };
  // A range with one value in it has no steps to look at.
  if (single(d)) return { ...ends, window: { from: x(d.low), to: x(d.low) }, cells: [], dot: null, ring: null };
  // The close-up: three steps on each side of the value's own, or the last steps before the end it is past.
  const first = d.side === "above" ? STEPS - CLOSE + 2 : d.side === "below" ? -2 : Math.min(STEPS - 1, Math.max(0, d.index)) - 3;
  const w = width / CLOSE;
  const at = (v: number): number => ((v - d.low) / d.step - first) * w;
  const cells: Cell[] = [];
  for (let k = 0; k < CLOSE; k++) {
    const step = first + k;
    const kind = step < 0 ? "below" : step >= STEPS ? "above" : "step";
    const last = cells[cells.length - 1];
    if (kind !== "step" && last?.kind === kind) last.w += w;
    else cells.push({ x: k * w, w, code: kind === "below" ? -128 : kind === "above" ? 127 : step - 128, kind });
  }
  const edge = (step: number): number => x(d.low + step * d.step);
  return {
    ...ends,
    window: { from: edge(Math.max(0, first)), to: edge(Math.min(STEPS, first + CLOSE)) },
    cells,
    dot: d.side === "inside" ? at(d.value) : null,
    ring: at(d.back),
  };
}

/** The radius of `count` dots on a ruler `width` wide with `room` over its line: large enough that their piles are seen, small enough that they fit. */
export const dotSize = (count: number, width: number, room: number): number => Math.min(4.4, Math.max(1.1, Math.sqrt((width * room) / Math.max(1, count)) / 4.4));

/** Dots of radius `r` over the places `xs`, each on top of those already there; the piles close up when the highest would pass `room`. Heights are over the ruler's line. */
export function piles(xs: readonly number[], r: number, room: number): number[] {
  const wide = 2 * r + 0.8;
  const high = new Map<number, number>();
  const level = xs.map((x) => {
    const bin = Math.round(x / wide);
    const k = high.get(bin) ?? 0;
    high.set(bin, k + 1);
    return k;
  });
  const most = Math.max(1, ...high.values());
  const pitch = Math.min(2 * r + 0.5, most > 1 ? (room - 2 * r) / (most - 1) : room);
  return level.map((k) => r + 1 + k * pitch);
}

/** The two ends' labels, `a` and `b` wide, each under its end: moved apart where they would touch, and kept on the ruler. The results are their left edges. */
export function labels(low: number, high: number, a: number, b: number, width: number): [number, number] {
  const gap = 10;
  const into = (x: number, w: number): number => Math.min(width - w, Math.max(0, x));
  let [one, two] = [into(low - a / 2, a), into(high - b / 2, b)];
  if (one + a + gap > two) {
    const middle = (one + a + two) / 2;
    one = into(middle - a - gap / 2, a);
    two = into(one + a + gap, b);
    one = Math.min(one, two - gap - a);
  }
  return [one, two];
}
