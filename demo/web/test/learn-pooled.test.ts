// The level-zero item numbers can have gaps. The comparison table numbers
// the visible chunks in order, independently of their graph indexes.
import { test } from "node:test";
import assert from "node:assert/strict";
import { compared } from "../src/learn/runs/pooled.js";

test("Together and Apart use the same upper triangle, including orthogonal pairs", () => {
  const x = Float32Array.of(1, 0);
  const y = Float32Array.of(0, 1);
  assert.deepEqual(compared([0, 2, 5], [0, -0.25, 0.5], [x, y, x]), [
    { a: 0, b: 1, together: 0, apart: 0 },
    { a: 0, b: 2, together: -0.25, apart: 1 },
    { a: 1, b: 2, together: 0.5, apart: 0 },
  ]);
});

test("the comparison rejects missing pairs, bad scores and unusable independent rows", () => {
  const x = Float32Array.of(1, 0);
  for (const scores of [[], [1, 1], [NaN], [Infinity]]) {
    assert.throws(() => compared([0, 1], scores, [x, x]), /all the pairs/);
  }
  assert.throws(() => compared([0, 1], [1], [x]), /all the pairs/);
  for (const row of [new Float32Array(2), Float32Array.of(1), Float32Array.of(NaN, 1), Float32Array.of(1, Infinity)]) {
    assert.throws(() => compared([0, 1], [1], [x, row]), /finite, nonzero vector/);
  }
});
