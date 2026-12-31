import assert from "node:assert/strict";
import { test } from "node:test";
import { labelSpots, nearest, type Spot } from "../src/viz/labelspots.js";

// The twelve chunks of the lesson as the page places them at 1280 px, and at 390 px.
const WIDE: Spot[] = [[573.45, 300], [558.21, 311.02], [559.68, 292.69], [386.32, 68.67], [303.66, 84.06], [328.98, 79.85], [46, 330.28], [155.99, 308.98], [100.05, 310.65], [572.8, 323.05], [562.79, 309.55], [487.91, 136.93]];
const NARROW: Spot[] = [[277.3, 265.07], [270.27, 275.09], [270.94, 258.42], [190.98, 54.62], [152.85, 68.62], [164.53, 64.8], [34, 292.62], [84.73, 273.24], [58.93, 274.76], [276.99, 286.04], [272.38, 273.76], [237.84, 116.72]];
const size = (_: unknown, i: number): Spot => [i > 8 ? 18 : 9, 13];

for (const [name, at, field] of [["a desktop", WIDE, [660, 380]], ["a phone", NARROW, [330, 330]]] as const) {
  test(`no number of the lesson's map covers a dot or another number on ${name}`, () => {
    const sizes = at.map(size);
    const middles = labelSpots(at, sizes, 6, field).map(([x, y], i) => [at[i][0] + x, at[i][1] + y]);
    middles.forEach(([x, y], i) => {
      const [w, h] = sizes[i];
      assert.ok(x - w / 2 > 0 && y - h / 2 > 0 && x + w / 2 < field[0] && y + h / 2 < field[1], `${i + 1} is on the map`);
      at.forEach(([u, v], k) => {
        const clear = Math.hypot(Math.max(0, Math.abs(u - x) - w / 2), Math.max(0, Math.abs(v - y) - h / 2));
        assert.ok(clear >= 6, `the number ${i + 1} covers dot ${k + 1}: ${clear.toFixed(1)}`);
      });
      middles.slice(0, i).forEach(([u, v], k) => {
        const apart = Math.abs(u - x) >= (w + sizes[k][0]) / 2 || Math.abs(v - y) >= (h + sizes[k][1]) / 2;
        assert.ok(apart, `the numbers ${i + 1} and ${k + 1} overlap`);
      });
    });
  });
}

test("a dot by itself has its number over it, and at the top edge not", () => {
  assert.deepEqual(labelSpots([[50, 50]], [[9, 13]], 6, [100, 100]).map(([x, y]) => [Math.round(x), Math.round(y)]), [[0, -17]]);
  assert.ok(labelSpots([[50, 8]], [[9, 13]], 6, [100, 100])[0][1] > -7);
});

test("pointing reads the nearest dot, also where two of them overlap", () => {
  assert.equal(nearest(WIDE, [572, 322], 16), 9);
  assert.equal(nearest(WIDE, [562, 309], 16), 10);
  assert.equal(nearest(WIDE, [559, 311.5], 16), 1);
  assert.equal(nearest(WIDE, [400, 200], 16), null);
});
