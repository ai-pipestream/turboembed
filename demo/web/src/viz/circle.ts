// The arithmetic of the circle in the centroids lesson: points of length
// 1 in two dimensions, given by their angles in degrees, and their
// average. The average of unit vectors lies inside the circle, shorter
// the more the points disagree, and its length is fixed by how alike
// they are on average (`lengthFrom`). Nothing here touches a page, so
// it is tested under Node.

/** The average of some unit vectors: where it is, how long it is, and its direction. */
export interface Average {
  x: number;
  y: number;
  length: number;
  /** The direction in degrees in [0, 360); null when the average is too short to have one. */
  angle: number | null;
}

/** Below this length an average has no direction worth the name. */
const NONE = 1e-9;

const radians = (degrees: number): number => (degrees * Math.PI) / 180;

/** `degrees` turned into [0, 360). */
export function wrap(degrees: number): number {
  const w = degrees % 360;
  // A remainder of -0 or of 360 after rounding both mean 0.
  const out = w < 0 ? w + 360 : w;
  return out >= 360 || Object.is(out, -0) ? 0 : out;
}

/** The mean of the unit vectors (cos, sin) at each of `degrees`. */
export function average(degrees: number[]): Average {
  if (!degrees.length) throw new Error("an average needs at least one point");
  let [x, y] = [0, 0];
  for (const d of degrees) {
    x += Math.cos(radians(d));
    y += Math.sin(radians(d));
  }
  [x, y] = [x / degrees.length, y / degrees.length];
  const length = Math.hypot(x, y);
  const angle = length < NONE ? null : wrap((Math.atan2(y, x) * 180) / Math.PI);
  return { x, y, length, angle };
}

/** The mean of cos(a_i - a_j) over every pair i < j; null for fewer than two points. */
export function pairCosine(degrees: number[]): number | null {
  if (degrees.length < 2) return null;
  let [sum, pairs] = [0, 0];
  for (let i = 0; i < degrees.length; i++) {
    for (let j = i + 1; j < degrees.length; j++) {
      sum += Math.cos(radians(degrees[i] - degrees[j]));
      pairs += 1;
    }
  }
  return sum / pairs;
}

/**
 * The length of the average of `n` unit vectors whose cosines to each
 * other average `pairCosine`. The square of the sum is n for the points
 * themselves plus twice the sum over the pairs, which is n (n - 1) times
 * the mean pair cosine; divided by n squared, that is this.
 */
export function lengthFrom(n: number, pairCosine: number): number {
  return Math.sqrt(Math.max(0, (1 + (n - 1) * pairCosine) / n));
}

/** The angle in degrees in [0, 360) of the point (x, y) seen from the centre, with y up. */
export function angleAt(x: number, y: number): number {
  return wrap((Math.atan2(y, x) * 180) / Math.PI);
}

/** `n` points spread evenly over 40 degrees centred on 90, each in the middle of its share of the 40. */
export function together(n: number): number[] {
  const count = Math.max(1, n);
  return Array.from({ length: count }, (_, i) => 70 + (40 * (i + 0.5)) / count);
}

/** `n` points evenly round the whole circle from 90: their average is 0 for two or more. */
export function around(n: number): number[] {
  return Array.from({ length: Math.max(1, n) }, (_, i) => wrap(90 + (360 * i) / Math.max(1, n)));
}

/** Half of `n` points at 0 and the rest at 180; an odd one out goes to 0. */
export function opposite(n: number): number[] {
  const at0 = Math.ceil(Math.max(1, n) / 2);
  return Array.from({ length: Math.max(1, n) }, (_, i) => (i < at0 ? 0 : 180));
}

/** The turn from `from` to `to` the short way round, in degrees in [-180, 180). */
export function shortWay(from: number, to: number): number {
  return wrap(to - from + 180) - 180;
}
