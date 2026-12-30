// The circle of the centroids lesson, with no page: the average of
// points on a circle, how alike they are, the identity that ties the
// two together, and the presets the figure's buttons set.

import { test } from "node:test";
import assert from "node:assert/strict";
import { angleAt, around, average, lengthFrom, opposite, pairCosine, shortWay, together, wrap } from "../src/viz/circle.js";

const near = (actual: number, expected: number, within: number, what: string): void => {
  assert.ok(Math.abs(actual - expected) <= within, `${what}: ${actual}, expected ${expected} within ${within}`);
};

test("the average of points on a circle is the mean of their unit vectors", () => {
  const one = average([0]);
  near(one.x, 1, 1e-12, "x of one point at 0");
  near(one.y, 0, 1e-12, "y of one point at 0");
  near(one.length, 1, 1e-12, "one point is its own average");
  near(one.angle ?? -1, 0, 1e-9, "its angle");
  const right = average([0, 90]);
  near(right.x, 0.5, 1e-12, "x of 0 and 90");
  near(right.y, 0.5, 1e-12, "y of 0 and 90");
  near(right.length, Math.SQRT1_2, 1e-12, "length of 0 and 90");
  near(right.angle ?? -1, 45, 1e-9, "angle of 0 and 90");
  // The lesson's own four points.
  const own = average([20, 50, 95, 140]);
  near(own.length, 0.7106, 5e-5, "the lesson's length");
  near(own.angle ?? -1, 75.13, 5e-3, "the lesson's angle");
  // A direction below the axis is still in [0, 360).
  near(average([-30]).angle ?? -1, 330, 1e-9, "angle of -30");
  near(average([350, 10]).angle ?? -1, 0, 1e-9, "angle across 0");
});

test("an average too short has no direction, and no points have no average", () => {
  const cancel = average([0, 180]);
  assert.ok(cancel.length < 1e-12, `0 and 180 cancel: ${cancel.length}`);
  assert.equal(cancel.angle, null);
  assert.throws(() => average([]), /at least one point/);
});

test("the pair cosine is the mean cosine over every pair", () => {
  assert.equal(pairCosine([]), null);
  assert.equal(pairCosine([40]), null);
  near(pairCosine([10, 10]) ?? NaN, 1, 1e-12, "a point and itself");
  near(pairCosine([0, 90]) ?? NaN, 0, 1e-12, "a right angle");
  near(pairCosine([0, 180]) ?? NaN, -1, 1e-12, "opposite points");
  // Three pairs: cos 90, cos 180, cos 90.
  near(pairCosine([0, 90, 180]) ?? NaN, -1 / 3, 1e-12, "three points");
});

test("the length of the average is fixed by the pair cosine", () => {
  const sets = [[20, 50, 95, 140], [0, 90], [0, 180], [0, 120, 240], [10, 11, 12, 13, 14], [5, 200, 300, 47, 90, 91, 359], [33, 33], [0, 0, 180]];
  for (const a of sets) {
    near(average(a).length, lengthFrom(a.length, pairCosine(a) ?? NaN), 1e-12, `the set ${a.join(", ")}`);
  }
  near(lengthFrom(1, 0), 1, 0, "one point");
  near(lengthFrom(4, 1), 1, 1e-15, "points that agree");
  near(lengthFrom(2, -1), 0, 0, "two opposite points");
  // Rounding below zero is held at zero, never a square root of a negative.
  assert.equal(lengthFrom(3, -0.5 - 1e-16), 0);
});

test("wrap turns any angle into [0, 360)", () => {
  assert.equal(wrap(0), 0);
  assert.equal(wrap(360), 0);
  assert.equal(wrap(-0), 0);
  assert.ok(Object.is(wrap(-0), 0), "no negative zero");
  assert.equal(wrap(-90), 270);
  assert.equal(wrap(725), 5);
  assert.equal(wrap(-725), 355);
  near(wrap(359.5), 359.5, 1e-12, "just under a turn");
  assert.equal(wrap(-1e-15), 0, "a hair below zero is zero, not 360");
});

test("angleAt reads a pointer's position with y up, on each axis", () => {
  assert.equal(angleAt(1, 0), 0);
  assert.equal(angleAt(0, 1), 90);
  assert.equal(angleAt(-1, 0), 180);
  assert.equal(angleAt(0, -1), 270);
  near(angleAt(1, 1), 45, 1e-12, "the diagonal");
  near(angleAt(3, -3), 315, 1e-12, "below the axis");
  assert.equal(angleAt(0, 0), 0, "the centre itself reads 0");
});

test("the presets keep the number of points and set their spread", () => {
  for (const n of [1, 2, 3, 4, 7, 8]) {
    assert.equal(together(n).length, n);
    assert.equal(around(n).length, n);
    assert.equal(opposite(n).length, n);
  }
  assert.deepEqual(together(4), [75, 85, 95, 105]);
  assert.deepEqual(together(2), [80, 100]);
  assert.deepEqual(together(1), [90]);
  assert.deepEqual(around(4), [90, 180, 270, 0]);
  assert.deepEqual(opposite(2), [0, 180]);
  assert.deepEqual(opposite(5), [0, 0, 0, 180, 180]);
  assert.ok(average(around(4)).length < 1e-12, "four points round the circle cancel");
  assert.ok(average(around(3)).length < 1e-12, "three points round the circle cancel");
  assert.ok(average(opposite(2)).length < 1e-12, "two opposite points cancel");
  assert.ok(average(together(4)).length > 0.97, "points close together nearly agree");
  near(average(opposite(3)).length, 1 / 3, 1e-12, "an odd one out leaves a third");
});

test("the short way round from one angle to another", () => {
  assert.equal(shortWay(10, 30), 20);
  assert.equal(shortWay(350, 10), 20);
  assert.equal(shortWay(10, 350), -20);
  assert.equal(shortWay(0, 180), -180);
  assert.equal(shortWay(90, 90), 0);
});
