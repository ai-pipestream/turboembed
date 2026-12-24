// The small forms of a vector, int8 and binary, as a page reads them:
// the ranges int8 needs, the value an int8 code stands for, the
// dimensions in which two rows of bits differ, and the order in which a
// search answers. The server makes the codes (core/src/quantize.rs).
// Nothing here makes one.

/** The lowest and the highest value of every dimension, over the vectors the ranges were calibrated on. */
export interface Ranges {
  low: Float32Array;
  high: Float32Array;
}

/** The three forms of some texts, one row a text, as one call returns them. */
export interface Forms {
  float32: Float32Array[];
  int8: Int8Array[];
  binary: Uint8Array[];
}

/** Which of `n` texts to calibrate on: `m` of them, evenly spaced from the first on, or all when there are no more. */
export function evenly(n: number, m: number): number[] {
  const take = Math.min(n, m);
  return Array.from({ length: take }, (_, i) => Math.floor((i * n) / take));
}

export function rangesOf(vectors: readonly ArrayLike<number>[]): Ranges {
  if (!vectors.length) throw new Error("there is no vector to take the ranges from");
  const dim = vectors[0].length;
  const low = new Float32Array(dim).fill(Infinity);
  const high = new Float32Array(dim).fill(-Infinity);
  for (const v of vectors) {
    for (let d = 0; d < dim; d++) {
      if (v[d] < low[d]) low[d] = v[d];
      if (v[d] > high[d]) high[d] = v[d];
    }
  }
  return { low, high };
}

/** The ranges as the server's input `int8_ranges` has them: every lowest value, then every highest. */
export const rangeTable = (r: Ranges): number[] => [...r.low, ...r.high];

/** How wide one of the 255 steps of a range is, in the 32-bit arithmetic the server divides in. */
export const stepOf = (low: number, high: number): number => Math.fround(Math.fround(high - low) / 255) || 1;

/**
 * The value an int8 code stands for: the middle of its step. The code
 * 127 is past the last step, so it stands for the highest value of the
 * range: everything above the range has it, and so has that value
 * itself, unless rounding puts it into the last step. A range with one
 * value in it has nothing but that value.
 */
export const valueOf = (code: number, low: number, high: number): number => (code === 127 || high === low ? high : low + (code + 128.5) * stepOf(low, high));

/** A row of int8 codes as the values they stand for. */
export function valuesOf(codes: ArrayLike<number>, r: Ranges): Float64Array {
  return Float64Array.from({ length: codes.length }, (_, d) => valueOf(codes[d], r.low[d], r.high[d]));
}

/** Which dimensions of `v` are outside their range. */
export function outside(v: ArrayLike<number>, r: Ranges): number[] {
  return Array.from({ length: v.length }, (_, d) => d).filter((d) => v[d] < r.low[d] || v[d] > r.high[d]);
}

/** The bit of dimension `d` in a row of bits: the first dimension is the top bit of the first byte. */
export const bitAt = (bits: Uint8Array, d: number): 0 | 1 => ((bits[d >> 3] >> (7 - (d & 7))) & 1 ? 1 : 0);

/** How many bits are 1 in each byte there is. */
const ONES = Uint8Array.from({ length: 256 }, (_, byte) => {
  let ones = 0;
  for (let b = byte; b; b >>= 1) ones += b & 1;
  return ones;
});

/** The Hamming distance: in how many dimensions two rows of bits differ. */
export function hamming(a: Uint8Array, b: Uint8Array): number {
  let n = 0;
  for (let i = 0; i < a.length; i++) n += ONES[a[i] ^ b[i]];
  return n;
}

/** The texts from the nearest on: the highest score first or, with `lowest`, the lowest. Texts with the same score stay in the order of the text. */
export function nearestFirst(scores: ArrayLike<number>, lowest = false): number[] {
  const sign = lowest ? 1 : -1;
  return Array.from({ length: scores.length }, (_, i) => i).sort((a, b) => sign * (scores[a] - scores[b]) || a - b);
}

/** The place of every text in an order, from 1. */
export function placesIn(order: readonly number[]): Int32Array {
  const places = new Int32Array(order.length);
  order.forEach((text, k) => (places[text] = k + 1));
  return places;
}

/** The first `candidates` of an order, sorted again by a better score, the highest first. */
export function rescored(order: readonly number[], candidates: number, scores: ArrayLike<number>): number[] {
  return order.slice(0, candidates).sort((a, b) => scores[b] - scores[a] || a - b);
}
