// The frames of the `run cosine` figure and the strip's arithmetic, with
// no page: twelve frames for 256 numbers, every sentence with the
// lesson's own figures, the singular and negative forms, what each frame
// sums, where a column stands as the sort slides, and what the cursor
// reads.

import { test } from "node:test";
import assert from "node:assert/strict";
import { H, LEFT, RIGHT, TOTAL_TOP, columnAt, ease, reads, slotAt, totalAt, totalRow } from "../src/learn/sumstrip.js";
import { unitOrZero } from "../src/viz/nearest.js";
import { sum, type Sum } from "../src/viz/sum.js";
import { f3, placesOf, story } from "../src/viz/sumstory.js";

/** A hand-made sum with the lesson's figures for its pair on potion-base-8M; only what the sentences read is filled. */
function lesson(): Sum {
  const adds = [0.355, 0.118, 0.079, 0.058, 0.05, 0.055, 0.024, 0.01];
  const totals = [0.355, 0.472, 0.551, 0.609, 0.659, 0.714, 0.738, 0.748];
  const products = new Array<number>(256).fill(0);
  return {
    a: products,
    b: products,
    products,
    cosine: 0.748,
    positive: { count: 187, sum: 0.778 },
    negative: { count: 69, sum: -0.029 },
    groups: adds.map((s, i) => ({ from: 32 * i + 1, to: 32 * (i + 1), sum: s, total: totals[i] })),
    order: products.map((_, i) => i),
    half: 14,
  };
}

test("256 numbers make twelve frames, with the lesson's sentences word for word", () => {
  const frames = story(lesson());
  assert.equal(frames.length, 12);
  assert.deepEqual(
    frames.map((f) => f.says),
    [
      "Each sentence came back as 256 numbers. A bar is one number: up when it is positive, down when it is negative.",
      "Multiply the two numbers in each dimension. 187 products are positive, where the two numbers have the same sign, and 69 are negative.",
      "Dimensions 1 to 32 add 0.355. The total so far is 0.355.",
      "Dimensions 33 to 64 add 0.118. The total so far is 0.472.",
      "Dimensions 65 to 96 add 0.079. The total so far is 0.551.",
      "Dimensions 97 to 128 add 0.058. The total so far is 0.609.",
      "Dimensions 129 to 160 add 0.050. The total so far is 0.659.",
      "Dimensions 161 to 192 add 0.055. The total so far is 0.714.",
      "Dimensions 193 to 224 add 0.024. The total so far is 0.738.",
      "Dimensions 225 to 256 add 0.010. The total so far is 0.748.",
      "All 256 products add up to 0.748. That sum is the cosine of the two sentences.",
      "The same products, largest first. The 14 largest alone add up to half of 0.748. The 69 negative ones take away 0.029.",
    ],
  );
});

test("each frame says what shows: the products, how many dimensions are summed, the group, the order and the final line", () => {
  const frames = story(lesson());
  assert.deepEqual(frames.map((f) => f.products), [false, true, true, true, true, true, true, true, true, true, true, true]);
  assert.deepEqual(frames.map((f) => f.upto), [0, 0, 32, 64, 96, 128, 160, 192, 224, 256, 256, 256]);
  assert.deepEqual(frames.map((f) => f.group), [-1, -1, 0, 1, 2, 3, 4, 5, 6, 7, -1, -1]);
  assert.deepEqual(frames.map((f) => f.sorted), [false, false, false, false, false, false, false, false, false, false, false, true]);
  assert.deepEqual(frames.map((f) => f.done), [false, false, false, false, false, false, false, false, false, false, true, true]);
});

test("a group that adds a negative amount says so with its sign", () => {
  const s = lesson();
  s.groups[3] = { ...s.groups[3], sum: -0.012 };
  assert.equal(story(s)[5].says, "Dimensions 97 to 128 add -0.012. The total so far is 0.609.");
});

test("a count of one reads in the singular", () => {
  const s = { ...lesson(), positive: { count: 1, sum: 0.9 }, negative: { count: 1, sum: -0.1 }, half: 1 };
  const frames = story(s);
  assert.equal(frames[1].says, "Multiply the two numbers in each dimension. 1 product is positive, where the two numbers have the same sign, and 1 is negative.");
  assert.equal(frames[11].says, "The same products, largest first. The largest alone adds up to half of 0.748. The 1 negative one takes away 0.100.");
});

test("a cosine of 0 or less tells what each sign adds and what is left", () => {
  const s = { ...lesson(), cosine: -0.076, positive: { count: 120, sum: 0.212 }, negative: { count: 136, sum: -0.288 }, half: 0 };
  assert.equal(story(s)[11].says, "The same products, largest first. The positive ones add 0.212 and the negative ones take away 0.288, which leaves -0.076.");
  assert.equal(story({ ...s, cosine: 0 })[11].says, "The same products, largest first. The positive ones add 0.212 and the negative ones take away 0.288, which leaves 0.000.");
});

test("with no negative product the sorted frame leaves out what they take away", () => {
  const s = { ...lesson(), positive: { count: 256, sum: 0.748 }, negative: { count: 0, sum: 0 } };
  const frames = story(s);
  assert.equal(frames[1].says, "Multiply the two numbers in each dimension. 256 products are positive, where the two numbers have the same sign, and 0 are negative.");
  assert.equal(frames[11].says, "The same products, largest first. The 14 largest alone add up to half of 0.748.");
});

test("a short vector has one group, and one frame, per dimension", () => {
  const s = sum([0.6, 0.8, 0], [0.8, 0.6, 0]);
  const frames = story(s);
  assert.equal(frames.length, 2 + 3 + 2);
  assert.equal(frames[0].says, "Each sentence came back as 3 numbers. A bar is one number: up when it is positive, down when it is negative.");
  assert.equal(frames[2].says, "Dimension 1 adds 0.480. The total so far is 0.480.");
  assert.equal(frames[4].says, "Dimension 3 adds 0.000. The total so far is 0.960.");
  assert.deepEqual(frames.map((f) => f.upto), [0, 0, 1, 2, 3, 3, 3]);
  assert.deepEqual(s.groups.map(placesOf), ["1", "2", "3"]);
  assert.equal(placesOf({ from: 1, to: 32, sum: 0, total: 0 }), "1 to 32");
});

test("numbers read to three decimals, and a zero has no minus sign", () => {
  assert.equal(f3(0.7484), "0.748");
  assert.equal(f3(-0.0123), "-0.012");
  assert.equal(f3(-0.0001), "0.000");
  assert.equal(f3(0), "0.000");
});

test("a column slides from its place to its rank as the sort goes from 0 to 1", () => {
  assert.equal(slotAt(12, 0, 0), 12);
  assert.equal(slotAt(12, 0, 1), 0);
  assert.equal(slotAt(12, 0, 0.5), 6);
  assert.equal(slotAt(3, 200, 0.25), 52.25);
  assert.equal(ease(0), 0);
  assert.equal(ease(1), 1);
  assert.equal(ease(0.5), 0.5);
  assert.equal(ease(-1), 0);
  assert.equal(ease(2), 1);
  for (let t = 0.05; t < 1; t += 0.05) assert.ok(ease(t) > ease(t - 0.05));
});

test("the pointer's column is the one under it, clamped to the strip", () => {
  const width = RIGHT - LEFT;
  assert.equal(columnAt(LEFT, 256), 0);
  assert.equal(columnAt(LEFT - 40, 256), 0);
  assert.equal(columnAt(RIGHT + 40, 256), 255);
  assert.equal(columnAt(RIGHT, 256), 255);
  assert.equal(columnAt(LEFT + width * (12.5 / 256), 256), 12);
  assert.equal(columnAt(LEFT + width / 2, 4), 2);
  assert.equal(columnAt(LEFT + width / 2, 0), 0);
});

test("the cursor reads a dimension's two numbers, their product and the total up to it in the frame's order", () => {
  // products: 0.3, -0.1, 0.4, 0.2 ; sorted: dimensions 2, 0, 3, 1.
  const s = sum([0.5, -0.5, 0.8, 0.4], [0.6, 0.2, 0.5, 0.5]);
  assert.equal(reads(s, 0, false), "Dimension 1: 0.500 × 0.600 = 0.300. The total up to here is 0.300.");
  assert.equal(reads(s, 2, false), "Dimension 3: 0.800 × 0.500 = 0.400. The total up to here is 0.600.");
  assert.equal(reads(s, 0, true), "Dimension 1: 0.500 × 0.600 = 0.300. The total up to here is 0.700.");
  assert.equal(reads(s, 1, true), "Dimension 2: -0.500 × 0.200 = -0.100. The total up to here is 0.800.");
  assert.equal(reads(s, null, false), "Point at a bar, or focus the strip and use the arrow keys, to read one dimension.");
  assert.ok(Math.abs(totalAt(s, 3, false) - s.cosine) < 1e-12);
  assert.ok(Math.abs(totalAt(s, 1, true) - s.cosine) < 1e-12);
});

test("every mark of the total's row stands inside the strip, for any range of totals", () => {
  // The name's glyphs stand up to 12.5 units over its baseline.
  const inside = (totals: number[], cosine: number, what: string): void => {
    const row = totalRow(totals, cosine);
    const ys = [...totals, cosine, 0].map(row.y);
    for (const [name, y] of [["the highest point", Math.min(...ys)], ["the lowest point", Math.max(...ys)], ["the zero line", row.zero], ["the cosine line", row.cosine]] as const) {
      assert.ok(y >= TOTAL_TOP && y <= H, `${what}: ${name} at ${y} is outside ${TOTAL_TOP} to ${H}`);
    }
    assert.ok(row.name - 12.5 >= TOTAL_TOP && row.name + 3 <= H, `${what}: the cosine's name at ${row.name} is outside the strip`);
    assert.ok(row.name > row.cosine, `${what}: the name stands under its line`);
  };
  // The lesson's Fogg pair: totals from 0 up to 0.748 in order of dimension, and up to the 0.778 of the positive ones sorted.
  inside([0, 0.355, 0.472, 0.551, 0.609, 0.659, 0.714, 0.738, 0.748, 0.778], 0.748, "Fogg");
  // The Mongolia pair: a total that goes negative, up to 0.296 sorted and down past the cosine of -0.076 in order of dimension.
  inside([0, 0.05, -0.12, -0.03, -0.09, -0.076, 0.296], -0.076, "Mongolia");
  // Made up: the cosine the lowest total of all, and a range from -1 to 1.
  inside([0.4, -0.5, -1], -1, "the cosine lowest");
  inside([1, -1, 0.3], 0.3, "from -1 to 1");
  // A vector of zeros: every total is 0.
  inside(new Array(256).fill(0), 0, "zeros");
  // The highest total is at the top of the plot and the lowest at its foot, the zero line between.
  const row = totalRow([0, 0.5, -0.25], 0.25);
  assert.ok(row.y(0.5) < row.y(0.25) && row.y(0.25) < row.zero && row.zero < row.y(-0.25));
});

test("a vector of zeros stays zeros: every product is 0, and the cosine reads 0.000", () => {
  const zeros = unitOrZero(new Array<number>(16).fill(0));
  assert.deepEqual(zeros, new Array(16).fill(0));
  const s = sum(zeros, unitOrZero(Array.from({ length: 16 }, (_, i) => i - 7.5)));
  assert.ok(s.products.every((p) => p === 0));
  assert.deepEqual([s.cosine, s.positive, s.negative, s.half], [0, { count: 0, sum: 0 }, { count: 0, sum: 0 }, 0]);
  const frames = story(s);
  assert.equal(frames[frames.length - 2].says, "All 16 products add up to 0.000. That sum is the cosine of the two sentences.");
  assert.ok(frames.every((f) => !f.says.includes("NaN")));
});
