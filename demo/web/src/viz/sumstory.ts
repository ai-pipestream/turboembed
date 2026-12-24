// The frames of the `run cosine` figure: the two vectors as bars, the
// product in every dimension, the products added a group of dimensions
// at a time to the cosine, then the same products in order of size. A frame
// is data; the strip (learn/sumstrip.ts) draws it and moves between
// frames.

import type { Group, Sum } from "./sum.js";

export interface SumFrame {
  /** What the frame shows, numbers included. */
  says: string;
  /** Whether the row of products shows. */
  products: boolean;
  /** How many dimensions are summed so far, in the frame's order. */
  upto: number;
  /** The group being added, or -1. */
  group: number;
  /** Whether the dimensions stand in order of product. */
  sorted: boolean;
  /** Whether the line at the final cosine shows. */
  done: boolean;
}

/** A number to three decimals, with no minus sign on a zero. */
export function f3(x: number): string {
  const t = x.toFixed(3);
  return t === "-0.000" ? "0.000" : t;
}

/** A group's dimensions as a reader reads them: `1 to 32`, or `7` for a group of one. */
export function placesOf(g: Group): string {
  return g.from === g.to ? String(g.from) : `${g.from} to ${g.to}`;
}

export function story(s: Sum): SumFrame[] {
  const d = s.products.length;
  const [P, N] = [s.positive.count, s.negative.count];
  const frame = (says: string, more: Partial<SumFrame> = {}): SumFrame => ({ says, products: true, upto: 0, group: -1, sorted: false, done: false, ...more });
  const frames: SumFrame[] = [
    frame(`Each sentence came back as ${d} number${d === 1 ? "" : "s"}. A bar is one number: up when it is positive, down when it is negative.`, { products: false }),
    frame(`Multiply the two numbers in each dimension. ${P === 1 ? "1 product is" : `${P} products are`} positive, where the two numbers have the same sign, and ${N} ${N === 1 ? "is" : "are"} negative.`),
  ];
  s.groups.forEach((g, i) => {
    const adds = g.from === g.to ? `Dimension ${g.from} adds` : `Dimensions ${g.from} to ${g.to} add`;
    frames.push(frame(`${adds} ${f3(g.sum)}. The total so far is ${f3(g.total)}.`, { upto: g.to, group: i }));
  });
  frames.push(frame(`All ${d} product${d === 1 ? "" : "s"} add up to ${f3(s.cosine)}. That sum is the cosine of the two sentences.`, { upto: d, done: true }));
  frames.push(frame(sorted(s), { upto: d, sorted: true, done: true }));
  return frames;
}

/** The sorted frame's sentence. */
function sorted(s: Sum): string {
  const lead = "The same products, largest first.";
  const N = s.negative.count;
  const away = f3(-s.negative.sum);
  if (s.cosine > 0) {
    const half = s.half === 1 ? `The largest alone adds up to half of ${f3(s.cosine)}.` : `The ${s.half} largest alone add up to half of ${f3(s.cosine)}.`;
    if (N === 0) return `${lead} ${half}`;
    return `${lead} ${half} ${N === 1 ? `The 1 negative one takes away ${away}.` : `The ${N} negative ones take away ${away}.`}`;
  }
  return `${lead} The positive ones add ${f3(s.positive.sum)} and the negative ones take away ${away}, which leaves ${f3(s.cosine)}.`;
}
