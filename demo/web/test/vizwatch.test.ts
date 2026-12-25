// The angle between two vectors, how it is written, and how a watch's
// hands get there.

import assert from "node:assert/strict";
import { test } from "node:test";
import { apart, cosineOf, counting, degreesOf, largestGap, onTheWay, roughly, timesOf } from "../src/viz/watch.js";

const near = (a: number, b: number, by = 1e-9): void => assert.ok(Math.abs(a - b) <= by, `${a} is not ${b}`);

test("the angle between two vectors does not depend on their lengths", () => {
  near(apart([1, 0], [0, 5]).degrees, 90);
  near(apart([1, 0], [3, 3]).degrees, 45);
  near(apart([2, 0], [-1, 0]).degrees, 180);
  near(apart([1, 0], [0.5, Math.sqrt(3) / 2]).cosine, 0.5);
  assert.deepEqual(apart([1, 2, 3], [1, 2, 3]), { cosine: 1, degrees: 0 });
});

test("a tiny angle keeps its digits, where the arc cosine of its cosine has none left", () => {
  const tiny = 1e-9;
  const { cosine, degrees } = apart([1, 0], [Math.cos(tiny), Math.sin(tiny)]);
  assert.equal(cosine, 1);
  assert.equal(Math.acos(cosine), 0);
  near(degrees / ((tiny * 180) / Math.PI), 1, 1e-6);
});

test("vectors that have no angle between them are refused", () => {
  assert.throws(() => apart([1, 2], [1, 2, 3]), /one vector has 2 numbers and the other 3/);
  assert.throws(() => apart([0, 0], [1, 0]), /a vector of zeros points nowhere/);
});

test("the largest difference between two numbers is found on either side of zero", () => {
  near(largestGap([0.1, -0.5, 0.2], [0.1, -0.2, 0.25]), 0.3);
  assert.equal(largestGap([1, 2], [1, 2]), 0);
});

test("a small number is written with the digits that count, and with no exponent", () => {
  assert.deepEqual([0.00061, 0.4467, 0.0999, 4.89, 24, 0, 1e-9].map(counting), ["0.00061", "0.45", "0.10", "4.9", "24", "0", "0.0000000010"]);
});

test("an angle has two decimals, and a tiny one has two digits that count", () => {
  assert.deepEqual([0, 0.000061, 0.04467, 0.0949, 0.0951, 0.0999, 0.48936, 7.0082, 24.1573, 180].map(degreesOf), ["0°", "0.000061°", "0.045°", "0.095°", "0.10°", "0.10°", "0.49°", "7.01°", "24.16°", "180.00°"]);
});

test("a cosine is written with six decimals", () => {
  assert.equal(cosineOf(0.99996352), "0.999964");
  assert.equal(cosineOf(1 - 5.7e-13), "1.000000");
});

test("how many times as far, to two digits that count or to a whole number", () => {
  assert.equal(timesOf(24.1573, 0.48936), "49");
  assert.equal(timesOf(4.21, 1), "4.2");
  assert.equal(timesOf(7.0082, 0.000061), "110,000");
  assert.equal(timesOf(1234, 1), "1,200");
  assert.deepEqual([62.4, 148, 1733, 9960].map(roughly), ["62", "150", "1,700", "10,000"]);
});

test("a few seconds are ticked off, and the hand stands between two ticks", () => {
  const at = (share: number): number => onTheWay(4.9, share);
  assert.equal(at(0), 0);
  assert.equal(at(1), 4.9);
  // Five ticks: at the end of each the hand is on a whole second, and at the end of the last on 4.9.
  near(at(0.19), 1);
  near(at(0.39), 2);
  near(at(0.59), 3);
  near(at(0.79), 4);
  near(at(0.99), 4.9);
  assert.equal(at(0.15), at(0.19));
  assert.ok(at(0.05) > 0 && at(0.05) < 1);
});

test("the hand never goes back, whatever it is on its way to", () => {
  for (const seconds of [0.0006, 0.45, 1, 4.9, 9.96, 10.2, 70.1, 241.6]) {
    let before = 0;
    for (let i = 0; i <= 200; i++) {
      const now = onTheWay(seconds, i / 200);
      assert.ok(now >= before - 1e-12 && now <= seconds + 1e-12, `${seconds} at ${i}`);
      before = now;
    }
    assert.equal(before, seconds);
  }
});
