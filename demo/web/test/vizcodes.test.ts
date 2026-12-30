// The small forms of a vector as a page reads them, against the rules
// the server makes them by (bookfixture.ts has a copy of those).

import { test } from "node:test";
import assert from "node:assert/strict";
import { binaryRow, int8Row, vectorOf } from "./bookfixture.js";
import { bitAt, evenly, hamming, nearestFirst, outside, placesIn, rangesOf, rangeTable, rescored, stepOf, valueOf, valuesOf } from "../src/viz/codes.js";

const texts = Array.from({ length: 40 }, (_, i) => `sentence ${i * i} of a book about ${"cats dogs hats"[i % 14]} and tea`);
const vectors = texts.map(vectorOf);

test("calibration takes texts evenly spaced through the book, from the first on, or all when there are fewer", () => {
  assert.deepEqual(evenly(10, 4), [0, 2, 5, 7]);
  assert.deepEqual(evenly(3, 100), [0, 1, 2]);
  assert.deepEqual(evenly(1393, 2), [0, 696]);
  assert.equal(new Set(evenly(1393, 1000)).size, 1000);
});

test("a range is the lowest and the highest value of a dimension, and the server gets every lowest one first", () => {
  const r = rangesOf([Float32Array.of(1, -2, 0.5), Float32Array.of(-1, 4, 0.5), Float32Array.of(0, 0, 0.5)]);
  assert.deepEqual([[...r.low], [...r.high]], [[-1, -2, 0.5], [1, 4, 0.5]]);
  assert.deepEqual(rangeTable(r), [-1, -2, 0.5, 1, 4, 0.5]);
  assert.throws(() => rangesOf([]), { message: "there is no vector to take the ranges from" });
});

test("a code reads back as the middle of its step, so a value inside its range is off by half a step at most", () => {
  const r = rangesOf(vectors);
  for (const v of vectors) {
    const codes = int8Row(v, r);
    const back = valuesOf(codes, r);
    for (let d = 0; d < v.length; d++) {
      const step = stepOf(r.low[d], r.high[d]);
      assert.ok(Math.abs(back[d] - v[d]) <= step * 0.501, `dimension ${d}: ${v[d]} reads back as ${back[d]}`);
      // The value read back has the same code again.
      assert.equal(int8Row([back[d]], { low: r.low.slice(d, d + 1), high: r.high.slice(d, d + 1) })[0], codes[d]);
    }
  }
});

test("a value outside its range gets the code of the end it is past, and reads back as that end", () => {
  const r = { low: Float32Array.of(-1, -1), high: Float32Array.of(1, 1) };
  assert.deepEqual([...int8Row([7, -7], r)], [127, -128]);
  assert.equal(valueOf(127, -1, 1), 1);
  assert.ok(Math.abs(valueOf(-128, -1, 1) + 1) < 2 / 255);
  assert.deepEqual(outside([7, -1], r), [0]);
  assert.deepEqual(outside([1, -1.5], r), [1]);
  assert.deepEqual(outside([1, -1], r), [], "the ends themselves are inside");
});

test("a range with one value in it reads back as that value, whatever the code", () => {
  const r = rangesOf([Float32Array.of(0.25)]);
  assert.equal(stepOf(0.25, 0.25), 1, "the server divides by 1 then");
  for (const x of [0.25, 0.3, -0.9]) assert.equal(valueOf(int8Row([x], r)[0], 0.25, 0.25), 0.25);
});

test("the first dimension is the top bit of the first byte, and a bit is 1 when its value is above zero", () => {
  const v = [0.1, -0.2, 0, 0.4, -1, -1, -1, 0.0001, 3];
  const bits = binaryRow(v);
  assert.deepEqual([...bits], [0b10010001, 0b10000000]);
  assert.deepEqual(v.map((_, d) => bitAt(bits, d)), [1, 0, 0, 1, 0, 0, 0, 1, 1]);
});

test("the Hamming distance is the number of dimensions whose bits differ", () => {
  for (let i = 1; i < vectors.length; i++) {
    const [a, b] = [binaryRow(vectors[i - 1]), binaryRow(vectors[i])];
    const differ = [...vectors[i]].filter((x, d) => x > 0 !== vectors[i - 1][d] > 0).length;
    assert.equal(hamming(a, b), differ);
  }
  assert.equal(hamming(Uint8Array.of(255, 0), Uint8Array.of(0, 1)), 9);
});

test("the nearest come first, and texts with the same score stay in the order of the book", () => {
  assert.deepEqual(nearestFirst([0.1, 0.9, 0.9, -1]), [1, 2, 0, 3]);
  assert.deepEqual(nearestFirst([7, 3, 3, 9], true), [1, 2, 0, 3]);
  assert.deepEqual([...placesIn([1, 2, 0, 3])], [3, 1, 2, 4]);
});

test("rescoring sorts the candidates by the better score, and leaves everything else out", () => {
  const order = [4, 2, 0, 1, 3];
  assert.deepEqual(rescored(order, 3, [0.5, 1, 0.7, 1, 0.5]), [2, 0, 4]);
  assert.deepEqual(order, [4, 2, 0, 1, 3], "the order it was given stays as it was");
  assert.deepEqual(rescored(order, 100, [0.5, 1, 0.7, 1, 0.5]), [1, 3, 2, 0, 4]);
});
