// The sum behind the `run cosine` figure, with no page: the products and
// their sum, what each sign adds, the groups of dimensions, the order of the
// products and how many of the largest make half the cosine.

import { test } from "node:test";
import assert from "node:assert/strict";
import { ranks, running, sum } from "../src/viz/sum.js";

const near = (got: number, want: number, eps = 1e-12, what = "") => assert.ok(Math.abs(got - want) <= eps, `${what} ${got} is not ${want} within ${eps}`);

/** A small seeded generator, so every run draws the same numbers. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const randomVector = (rand: () => number, d: number) => Array.from({ length: d }, () => rand() * 2 - 1);

test("the products are dimension by dimension, and the cosine is their sum", () => {
  const s = sum([0.5, -0.5, 0.5, 0.5], [0.5, 0.5, -0.5, 0.5]);
  assert.deepEqual(s.products, [0.25, -0.25, -0.25, 0.25]);
  assert.equal(s.cosine, 0);
  const rand = mulberry32(5);
  const [a, b] = [randomVector(rand, 256), randomVector(rand, 256)];
  const t = sum(a, b);
  t.products.forEach((p, i) => assert.equal(p, a[i] * b[i]));
  let want = 0;
  for (let i = 0; i < 256; i++) want += a[i] * b[i];
  assert.equal(t.cosine, want);
  assert.equal(t.a, a);
  assert.equal(t.b, b);
});

test("each sign has its count and its sum, which together make the cosine; a zero product is neither", () => {
  const s = sum([1, 2, -3, 0, 4], [1, -1, -2, 5, 0.5]);
  // products: 1, -2, 6, 0, 2
  assert.deepEqual(s.positive, { count: 3, sum: 9 });
  assert.deepEqual(s.negative, { count: 1, sum: -2 });
  assert.equal(s.cosine, 7);
  const rand = mulberry32(11);
  const t = sum(randomVector(rand, 300), randomVector(rand, 300));
  assert.equal(t.positive.count + t.negative.count, 300);
  near(t.positive.sum + t.negative.sum, t.cosine, 1e-12);
  assert.ok(t.positive.sum > 0 && t.negative.sum < 0);
});

test("256 dimensions make eight groups of 32 whose totals end at the cosine", () => {
  const rand = mulberry32(3);
  const s = sum(randomVector(rand, 256), randomVector(rand, 256));
  assert.equal(s.groups.length, 8);
  s.groups.forEach((g, i) => {
    assert.equal(g.from, 32 * i + 1);
    assert.equal(g.to, 32 * (i + 1));
    let want = 0;
    for (let k = g.from - 1; k < g.to; k++) want += s.products[k];
    near(g.sum, want, 1e-12, `group ${i}`);
    near(g.total, s.groups.slice(0, i + 1).reduce((t, h) => t + h.sum, 0), 1e-12, `total ${i}`);
  });
  near(s.groups[7].total, s.cosine, 1e-12);
});

test("when the width does not divide, the last group takes the rest", () => {
  const rand = mulberry32(4);
  const s = sum(randomVector(rand, 300), randomVector(rand, 300));
  assert.deepEqual(s.groups.map((g) => [g.from, g.to]), [[1, 37], [38, 74], [75, 111], [112, 148], [149, 185], [186, 222], [223, 259], [260, 300]]);
  near(s.groups[7].total, s.cosine, 1e-12);
  const ten = sum(randomVector(rand, 10), randomVector(rand, 10));
  assert.deepEqual(ten.groups.map((g) => g.to - g.from + 1), [1, 1, 1, 1, 1, 1, 1, 3]);
  // Another number of groups.
  assert.deepEqual(sum(randomVector(rand, 12), randomVector(rand, 12), 4).groups.map((g) => [g.from, g.to]), [[1, 3], [4, 6], [7, 9], [10, 12]]);
});

test("with fewer than eight dimensions there is one group per dimension", () => {
  const s = sum([1, 2, 3], [4, 5, -6]);
  assert.deepEqual(s.groups, [
    { from: 1, to: 1, sum: 4, total: 4 },
    { from: 2, to: 2, sum: 10, total: 14 },
    { from: 3, to: 3, sum: -18, total: -4 },
  ]);
});

test("the order is the dimensions by product, largest first, equal products by dimension", () => {
  const s = sum([1, 1, 1, 1, 1, 1], [0.2, -0.1, 0.5, 0.2, -0.3, 0.5]);
  assert.deepEqual(s.order, [2, 5, 0, 3, 1, 4]);
  const rand = mulberry32(9);
  const t = sum(randomVector(rand, 256), randomVector(rand, 256));
  for (let k = 1; k < 256; k++) assert.ok(t.products[t.order[k - 1]] >= t.products[t.order[k]]);
  assert.deepEqual([...t.order].sort((x, y) => x - y), Array.from({ length: 256 }, (_, i) => i));
});

test("half is how many of the largest products first reach half the cosine, and 0 for a cosine of 0 or less", () => {
  // products 0.4, 0.3, 0.2, 0.1, -0.2: cosine 0.8, half 0.4, reached by the largest alone.
  assert.equal(sum([0.4, 0.3, 0.2, 0.1, -0.2], [1, 1, 1, 1, 1]).half, 1);
  // products 0.3, 0.3, 0.3, -0.1: cosine 0.8, half 0.4: 0.3 is short, 0.6 reaches it.
  assert.equal(sum([0.3, 0.3, 0.3, -0.1], [1, 1, 1, 1]).half, 2);
  // Exactly half counts as reaching it: products 0.2 x 4, cosine 0.8, half 0.4 at two.
  assert.equal(sum([0.25, 0.25, 0.25, 0.25], [0.8, 0.8, 0.8, 0.8]).half, 2);
  assert.equal(sum([0.3, -0.4], [1, 1]).half, 0);
  assert.equal(sum([1, -1], [1, 1]).half, 0);
  assert.equal(sum([], []).half, 0);
});

test("running totals follow an order, and ranks undo it", () => {
  assert.deepEqual(running([1, -2, 3]), [1, -1, 2]);
  assert.deepEqual(running([1, -2, 3], [2, 0, 1]), [3, 4, 2]);
  assert.deepEqual(ranks([2, 0, 1]), [1, 2, 0]);
  const s = sum([0.2, -0.1, 0.5], [1, 1, 1]);
  const r = ranks(s.order);
  s.order.forEach((place, k) => assert.equal(r[place], k));
});

test("two vectors of different widths are refused", () => {
  assert.throws(() => sum([1, 2], [1, 2, 3]), /different widths: 2 and 3/);
});
