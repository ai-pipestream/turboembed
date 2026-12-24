// A cosine between two vectors of length 1 is one sum: the two numbers
// in each dimension multiplied, and the products added. This is that sum
// with its parts kept: the products, what the positive and the negative
// ones add, what each group of dimensions adds, and the products in order
// of size. No page; the strip (learn/sumstrip.ts) draws it.

/** One group of dimensions: `from` and `to` are 1-based and inclusive, `sum` what its products add, `total` the sum up to its end. */
export interface Group {
  from: number;
  to: number;
  sum: number;
  total: number;
}

export interface Sum {
  a: number[];
  b: number[];
  /** `a[i] * b[i]`. */
  products: number[];
  /** The products' sum, added in order of dimension. */
  cosine: number;
  positive: { count: number; sum: number };
  negative: { count: number; sum: number };
  groups: Group[];
  /** The dimensions (0-based) by product, largest first; equal products by dimension. */
  order: number[];
  /** How many of the largest products it takes for their sum to first reach half the cosine; 0 when the cosine is 0 or less. */
  half: number;
}

/**
 * The sum of `a` and `b` in its parts, with the dimensions in `groups`
 * groups of equal size, the last taking the rest when the width does
 * not divide, and one group per dimension when there are fewer of them.
 * Throws when the two widths differ.
 */
export function sum(a: number[], b: number[], groups = 8): Sum {
  if (a.length !== b.length) throw new Error(`vectors of different widths: ${a.length} and ${b.length}`);
  const d = a.length;
  const products = a.map((x, i) => x * b[i]);
  const positive = { count: 0, sum: 0 };
  const negative = { count: 0, sum: 0 };
  let cosine = 0;
  for (const p of products) {
    cosine += p;
    if (p > 0) {
      positive.count++;
      positive.sum += p;
    } else if (p < 0) {
      negative.count++;
      negative.sum += p;
    }
  }
  const order = products.map((_, i) => i).sort((i, j) => products[j] - products[i] || i - j);
  return { a, b, products, cosine, positive, negative, groups: grouped(products, groups), order, half: halfOf(products, order, cosine) };
}

/** The groups of `products`: `count` of equal size, or one per dimension when there are fewer. */
function grouped(products: number[], count: number): Group[] {
  const d = products.length;
  const n = Math.max(1, Math.min(Math.floor(count), d));
  const size = Math.floor(d / n);
  const out: Group[] = [];
  let total = 0;
  for (let g = 0; g < n && d > 0; g++) {
    const from = g * size;
    const to = g === n - 1 ? d : from + size;
    let s = 0;
    for (let i = from; i < to; i++) s += products[i];
    total += s;
    out.push({ from: from + 1, to, sum: s, total });
  }
  return out;
}

function halfOf(products: number[], order: number[], cosine: number): number {
  if (!(cosine > 0)) return 0;
  let s = 0;
  for (let k = 0; k < order.length; k++) {
    s += products[order[k]];
    if (s >= cosine / 2) return k + 1;
  }
  return order.length;
}

/** The running total after each dimension, taken in `order` (by dimension when it is left out). */
export function running(products: number[], order?: number[]): number[] {
  const out = new Array<number>(products.length);
  let s = 0;
  for (let k = 0; k < products.length; k++) {
    s += products[order ? order[k] : k];
    out[k] = s;
  }
  return out;
}

/** Each dimension's position in `order`: the inverse of the order. */
export function ranks(order: number[]): number[] {
  const out = new Array<number>(order.length);
  order.forEach((place, k) => (out[place] = k));
  return out;
}
