// Where everything stands on the ruler of one dimension in `run
// quantize`: the ends of the range, the value, and the close-up of the
// steps around it.

import { test } from "node:test";
import assert from "node:assert/strict";
import { binaryRow, int8Row } from "./bookfixture.js";
import { dimensionOf, type Dimension } from "../src/viz/quantstory.js";
import { CLOSE, dotSize, labels, piles, rulerMap } from "../src/viz/rulermap.js";

/** The dimension with `value` in the range from `low` to `high`. */
function dim(value: number, low: number, high: number): Dimension {
  const ranges = { low: Float32Array.of(low), high: Float32Array.of(high) };
  const values = Float32Array.of(value);
  return dimensionOf({ text: "", values, codes: int8Row(values, ranges), bits: binaryRow(values), ranges, samples: [Float32Array.of(low), Float32Array.of(high)] }, 0);
}

const near = (a: number | null, b: number, what: string): void => assert.ok(a !== null && Math.abs(a - b) < 0.02, `${what}: ${a}, not ${b}`);

test("the range fills the ruler between its two margins, and a value outside takes the margin's place", () => {
  const inside = rulerMap(dim(0.5, -1, 1), 700);
  assert.deepEqual([inside.low, inside.value, inside.high, inside.zero], [46, 502, 654, 350]);
  const above = rulerMap(dim(3, -1, 1), 700);
  assert.deepEqual([above.low, above.high, above.value, above.zero], [46, 350, 654, 198]);
  const below = rulerMap(dim(-3, -1, 1), 700);
  assert.deepEqual([below.value, below.low, below.high], [46, 350, 654]);
  assert.equal(rulerMap(dim(0.5, 0.25, 1), 700).zero, null, "zero is not between 0.25 and 1");
  const phone = rulerMap(dim(0.5, -1, 1), 340);
  assert.deepEqual([phone.low, phone.high], [41, 299]);
});

test("the close-up has the value's step in the middle, with its code, and the value read back in the middle of that step", () => {
  for (const value of [-0.97, -0.5, 0.001, 0.3333, 0.97]) {
    const d = dim(value, -1, 1);
    const m = rulerMap(d, 700);
    assert.deepEqual(m.cells.map((c) => c.code), Array.from({ length: CLOSE }, (_, k) => d.code - 3 + k));
    assert.ok(m.cells.every((c) => c.kind === "step" && c.w === 100));
    near(m.ring, 350, "the value read back");
    assert.ok(m.dot !== null && m.dot >= 299.9 && m.dot <= 400.1, `the value is in its own step: ${m.dot}`);
    near(m.window.from, m.low + ((d.code + 128 - 3) * (m.high - m.low)) / 255, "where the close-up starts on the ruler");
    near(m.window.to, m.low + ((d.code + 128 + 4) * (m.high - m.low)) / 255, "where it ends");
  }
});

test("past an end of the range the close-up has one wide cell, with that end's code", () => {
  const above = rulerMap(dim(3, -1, 1), 700);
  assert.deepEqual(above.cells.map((c) => [c.kind, c.code, c.w]), [["step", 122, 100], ["step", 123, 100], ["step", 124, 100], ["step", 125, 100], ["step", 126, 100], ["above", 127, 200]]);
  assert.equal(above.dot, null, "the value is outside, so it is in no step");
  near(above.ring, 500, "it reads back as the highest value, where the steps end");
  const below = rulerMap(dim(-3, -1, 1), 700);
  assert.deepEqual(below.cells.map((c) => [c.kind, c.code, c.w]), [["below", -128, 200], ["step", -128, 100], ["step", -127, 100], ["step", -126, 100], ["step", -125, 100], ["step", -124, 100]]);
  near(below.ring, 250, "it reads back as the middle of the first step");
});

test("a value at an end of its range is inside it: the lowest is in the first step, and the highest has the code 127", () => {
  const lowest = dim(-1, -1, 1);
  assert.deepEqual([lowest.side, lowest.code, lowest.index], ["inside", -128, 0]);
  assert.deepEqual(rulerMap(lowest, 700).cells.map((c) => c.code), [-128, -128, -127, -126, -125]);
  // A step of this range is 1/256 exactly, so 255 of them reach its end exactly.
  const highest = dim(255 / 256, 0, 255 / 256);
  assert.deepEqual([highest.side, highest.code, highest.index, highest.off], ["inside", 127, 255, 0]);
  const m = rulerMap(highest, 700);
  assert.deepEqual(m.cells.map((c) => c.code), [123, 124, 125, 126, 127]);
  near(m.dot, 400, "it is where the steps end");
  near(m.ring, 400, "and it reads back as itself");
  // Where a step is rounded up, the highest value is still in the last one.
  const rounded = dim(1, -1, 1);
  assert.deepEqual([rounded.side, rounded.code, rounded.index], ["inside", 126, 254]);
  assert.ok(rounded.off < 0.004);
});

test("a range with one value in it has no steps, and nothing of the drawing is lost over it", () => {
  const m = rulerMap(dim(0.5, 0.25, 0.25), 700);
  assert.deepEqual([m.cells.length, m.dot, m.ring], [0, null, null]);
  assert.deepEqual([m.low, m.high, m.value], [46, 46, 654]);
  const same = rulerMap(dim(0.25, 0.25, 0.25), 700);
  assert.deepEqual([same.low, same.high, same.value], [46, 46, 46]);
});

test("dots in one place stand on each other, and a pile that would be too high closes up", () => {
  assert.deepEqual(piles([10, 100, 10, 10], 2, 60), [3, 3, 7.5, 12]);
  const many = piles(Array.from({ length: 200 }, () => 50), 2, 60);
  assert.ok(Math.max(...many) <= 60, `the highest of 200 is at ${Math.max(...many)}`);
  assert.deepEqual([...many].sort((a, b) => a - b), many, "each stands higher than the one before it");
});

test("the dots are as large as their number lets them be", () => {
  assert.equal(dotSize(2, 670, 60), 4.4);
  assert.equal(dotSize(100_000, 670, 60), 1.1);
  const [hundred, thousand] = [dotSize(100, 340, 60), dotSize(1000, 340, 60)];
  assert.ok(hundred > thousand && hundred < 4.4 && thousand > 1, `${hundred} and ${thousand}`);
});

test("the labels of the two ends never touch, and stay on the ruler", () => {
  for (const [low, high] of [[46, 624], [46, 60], [300, 301], [600, 624], [46, 46]]) {
    const [a, b] = labels(low, high, 92, 96, 670);
    assert.ok(a >= 0 && b + 96 <= 670 && a + 92 <= b, `${low} and ${high}: labels at ${a} and ${b}`);
  }
  assert.deepEqual(labels(100, 500, 80, 80, 670), [60, 460], "each under its own end when there is room");
});
