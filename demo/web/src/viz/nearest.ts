// The sums of the `run nearest` figure, apart from any picture: each
// text's cosine to the query, its angle and its rank, where each text
// stands on a globe whose top is the query, and where that globe is
// seen from.
//
// The globe keeps one thing exact: a text with cosine c to the query
// stands acos(c) from the top, so how far a dot is from the top is its
// true angle. Which side of the top it stands on is a summary of the
// rest: the two directions the texts spread most along once their part
// along the query is taken away.

import { directions, unit3, type Vec3 } from "./sphere.js";

/** The top of the globe, where the query stands. */
export const POLE: Vec3 = [0, 1, 0];

/** The cosines the circles round the top stand at, nearest first. */
export const RINGS = [0.75, 0.5, 0.25, 0];

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** `v` scaled to length 1. A vector of zeros points nowhere and stays zeros, so its cosine to anything is 0, as the Rust program prints it. */
export function unitOrZero(v: number[]): number[] {
  const n = Math.sqrt(dot(v, v));
  return n > 0 && Number.isFinite(n) ? v.map((x) => x / n) : v.map(() => 0);
}

/** The angle whose cosine is `c`, in degrees, with `c` held to [-1, 1]. */
export function angle(c: number): number {
  return (Math.acos(Math.min(1, Math.max(-1, c))) * 180) / Math.PI;
}

/** Each text's cosine to the query, its angle, and its place in the ranking. */
export interface Ranking {
  cosines: number[];
  degrees: number[];
  /** Each text's rank: 1 for the highest cosine. */
  ranks: number[];
  /** The texts' indexes, nearest first. Ties go to the earlier text. */
  order: number[];
}

/** The ranking of `texts` by their cosine to `query`, all of length 1 (or zeros). */
export function rank(query: number[], texts: number[][]): Ranking {
  const cosines = texts.map((v) => dot(query, v));
  const order = cosines.map((_, i) => i).sort((i, j) => cosines[j] - cosines[i] || i - j);
  const ranks = new Array<number>(texts.length).fill(0);
  order.forEach((i, r) => (ranks[i] = r + 1));
  return { cosines, degrees: cosines.map(angle), ranks, order };
}

/** A direction on the globe at `polar` radians from the top and `longitude` radians round it. */
export function onGlobe(polar: number, longitude: number): Vec3 {
  const s = Math.sin(polar);
  return [s * Math.cos(longitude), Math.cos(polar), s * Math.sin(longitude)];
}

/** Where each text stands on the globe. */
export interface Placement {
  at: Vec3[];
  /** Each text's longitude in radians, in (-pi, pi]: 0 for a text with nothing left once its part along the query is taken away. */
  longitude: number[];
}

/** Below this, a text's part off the query counts as none. */
const NONE = 1e-9;

/**
 * Each of `texts` (length 1, or zeros) on the globe of `query`: at its
 * true angle from the top, and round the top by the two main
 * directions of what is left of the texts once their part along the
 * query is taken away. The first direction leans toward the nearest
 * text, the second toward the next, so the same texts always stand in
 * the same places.
 */
export function placement(query: number[], texts: number[][], ranking: Ranking = rank(query, texts)): Placement {
  const rest = texts.map((v, i) => v.map((x, d) => x - ranking.cosines[i] * query[d]));
  const [u1, u2] = directions(rest, 2);
  const along = (u: number[] | undefined): number[] => rest.map((r) => (u ? dot(r, u) : 0));
  let [a, b] = [along(u1), along(u2)];
  // The nearest text with a part along a direction says which way it points.
  const sign = (parts: number[], from: number): number => {
    const first = ranking.order.slice(from).find((i) => Math.abs(parts[i]) > NONE);
    return first !== undefined && parts[first] < 0 ? -1 : 1;
  };
  const [s1, s2] = [sign(a, 0), sign(b, 1)];
  a = a.map((x) => x * s1);
  b = b.map((x) => x * s2);
  const longitude = texts.map((_, i) => (Math.hypot(a[i], b[i]) > NONE ? Math.atan2(b[i], a[i]) : 0));
  const at = texts.map((_, i) => unit3(onGlobe((angle(ranking.cosines[i]) * Math.PI) / 180, longitude[i]), POLE));
  return { at, longitude };
}

/** Where a globe is seen from: the direction toward the reader, the one kept up, and how far the view leans from the top, in degrees. */
export interface Camera {
  face: Vec3;
  up: Vec3;
  lean: number;
}

/** How far toward the reader a dot must face to be read clear of the ball's edge. */
export const CLEAR = 0.12;
/** The lean the camera prefers, in degrees, and the range it may choose from. */
const LEAN = 40;
const LEANS = [22, 58];

/**
 * The view of the globe: up is the top, and the view leans from the top
 * toward the longitude of the nearest text, so the top shows in the
 * upper part of the ball and the nearest text in front. The lean keeps
 * as many dots clear of the ball's edge as any lean in its range can,
 * and of those the one nearest 40 degrees.
 */
export function camera(at: Vec3[], longitude: number): Camera {
  let [best, clear] = [LEAN, -1];
  for (let lean = LEANS[0]; lean <= LEANS[1]; lean++) {
    const face = onGlobe((lean * Math.PI) / 180, longitude);
    const seen = at.filter((p) => p[0] * face[0] + p[1] * face[1] + p[2] * face[2] >= CLEAR).length;
    if (seen > clear || (seen === clear && Math.abs(lean - LEAN) < Math.abs(best - LEAN))) [best, clear] = [lean, seen];
  }
  return { face: onGlobe((best * Math.PI) / 180, longitude), up: POLE, lean: best };
}
