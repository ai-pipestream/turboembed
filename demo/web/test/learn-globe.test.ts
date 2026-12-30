// The parts of the globe that need no page: reading a colour, naming a
// palette place, and choosing the side of a pin its name stands on.

import { test } from "node:test";
import assert from "node:assert/strict";
import { HIT, clearest, hueName, nearestSpot, ringPoints } from "../src/learn/globe.js";
import { rgbOf } from "../src/learn/globe-surface.js";
import { HUES } from "../src/viz/scene.js";

test("a colour written as #rrggbb or #rgb reads as numbers, anything else as mid grey", () => {
  assert.deepEqual(rgbOf("#ff8000"), [255, 128, 0]);
  assert.deepEqual(rgbOf("#A0b1C2"), [160, 177, 194]);
  assert.deepEqual(rgbOf("#f80"), [255, 136, 0]);
  assert.deepEqual(rgbOf("  #0aF \n"), [0, 170, 255]);
  for (const bad of ["", "red", "#ff80", "#ff80001", "ff8000", "#ggg", "rgb(1, 2, 3)"]) assert.deepEqual(rgbOf(bad), [128, 128, 128], bad);
});

test("a palette place is named by the stylesheet, wrapping past the last, and -1 is the colour of no label", () => {
  assert.equal(hueName(0), "var(--hue-0)");
  assert.equal(hueName(HUES - 1), `var(--hue-${HUES - 1})`);
  assert.equal(hueName(HUES + 2), "var(--hue-2)");
  assert.equal(hueName(-1), "var(--hue-none)");
});

// The sides: 0 right, 1 left, 2 above, 3 below. A pin at the middle of
// the picture has no side that is toward the middle.
const MID = 210;
const W = 40;
/** A mark under where the name would stand on side 0 (right) or 1 (left) of a pin at x, y. */
const onRight = (x: number, y: number) => ({ x: x + 13 + W / 2, y, r: 3 });
const onLeft = (x: number, y: number) => ({ x: x - 13 - W / 2, y, r: 3 });
/** A mark under where the name would stand above the pin. */
const above = (x: number, y: number) => ({ x, y: y - 19, r: 3 });

test("with nothing in the way a name stands beside its pin, away from the middle of the picture", () => {
  assert.equal(clearest(MID, MID, W, [], -1, MID), 0);
  // Left of the middle, the right side is toward the other marks.
  assert.equal(clearest(MID - 100, MID, W, [], -1, MID), 1);
  assert.equal(clearest(MID + 100, MID, W, [], -1, MID), 0);
});

test("a name moves to a side clear of the marks", () => {
  assert.equal(clearest(MID, MID, W, [onRight(MID, MID)], -1, MID), 1);
  assert.equal(clearest(MID, MID, W, [onLeft(MID, MID)], -1, MID), 0);
  // Both sides taken: above, before below.
  assert.equal(clearest(MID, MID, W, [onRight(MID, MID), onLeft(MID, MID)], -1, MID), 2);
  assert.equal(clearest(MID, MID, W, [onRight(MID, MID), onLeft(MID, MID), above(MID, MID)], -1, MID), 3);
  // Marks far off crowd nothing.
  assert.equal(clearest(MID, MID, W, [{ x: 0, y: 0, r: 5 }, { x: 400, y: 400, r: 5 }], -1, MID), 0);
});

test("a name keeps its side while that side is still good enough", () => {
  // Left is held though right would be chosen fresh.
  assert.equal(clearest(MID, MID, W, [], 1, MID), 1);
  // Above is held, though beside reads better.
  assert.equal(clearest(MID, MID, W, [], 2, MID), 2);
  // Held left, with the middle on its side: still kept, the preference is not enough to move it.
  assert.equal(clearest(MID + 100, MID, W, [], 1, MID), 1);
  // A mark lands on the held side, and another side is clear: it moves.
  assert.equal(clearest(MID, MID, W, [onRight(MID, MID)], 0, MID), 1);
  assert.equal(clearest(MID, MID, W, [onLeft(MID, MID)], 1, MID), 0);
  // Every side but the held one has a mark: it stays, whatever it holds.
  const right = onRight(MID, MID);
  assert.equal(clearest(MID, MID, W, [onLeft(MID, MID), above(MID, MID), { x: MID, y: MID + 19, r: 3 }], 0, MID), 0);
  assert.equal(clearest(MID, MID, W, [right, onLeft(MID, MID), above(MID, MID), { x: MID, y: MID + 19, r: 3 }], 0, MID), 0);
});

test("a circle of one cosine holds every place with that cosine, and starts at its place nearest the reader", () => {
  const at: [number, number, number] = [0, Math.SQRT1_2, Math.SQRT1_2];
  const toward: [number, number, number] = [0, 0, 1];
  const turns = Array.from({ length: 13 }, (_, i) => (i / 12) * Math.PI * 2);
  for (const c of [0.75, 0.5, 0.25, 0, -0.3]) {
    const points = ringPoints(at, c, toward, turns);
    const facing = points.map((p) => p[2]);
    for (const p of points) {
      assert.ok(Math.abs(Math.hypot(...p) - 1) < 1e-12);
      assert.ok(Math.abs(p[0] * at[0] + p[1] * at[1] + p[2] * at[2] - c) < 1e-12);
    }
    assert.ok(facing.every((z) => z <= facing[0] + 1e-12), `cosine ${c}: point 0 is nearest the reader`);
  }
  // Looking straight along its centre, any start will do, and it is still the circle.
  for (const p of ringPoints([0, 0, 1], 0.5, [0, 0, 1], turns)) assert.ok(Math.abs(p[2] - 0.5) < 1e-12);
});

test("the pointer reads the mark whose middle is nearest, of those it is within reach of", () => {
  // Two dots 9 apart, as the lesson's 3 and 4 nearly are: the later one, drawn on top, reaches over the earlier one's middle.
  const spots = [
    { id: "t3", x: 100, y: 100, r: HIT },
    { id: "t2", x: 109, y: 100, r: HIT },
  ];
  assert.equal(nearestSpot(100, 100, spots), "t3", "on the middle of the one underneath");
  assert.equal(nearestSpot(109, 100, spots), "t2");
  assert.equal(nearestSpot(103, 102, spots), "t3");
  assert.equal(nearestSpot(106, 98, spots), "t2");
  // Halfway, the one drawn on top.
  assert.equal(nearestSpot(104.5, 100, spots), "t2");
  // Out of reach of both, and of an empty globe.
  assert.equal(nearestSpot(100, 100 + HIT + 0.5, spots), null);
  assert.equal(nearestSpot(100, 100, []), null);
  // Within reach of one only: that one, however near the other's middle is beyond it.
  assert.equal(nearestSpot(100 - HIT, 100, spots), "t3");
  // A pin and a dot at one place: the dot, drawn over the pins.
  assert.equal(nearestSpot(50, 50, [{ id: "q", x: 50, y: 50, r: HIT }, { id: "t0", x: 50, y: 50, r: HIT }]), "t0");
});
