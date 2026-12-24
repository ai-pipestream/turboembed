// Where the bar that keeps a reading in sight goes (learn/readbar.ts): to
// the edge of the window on the side of the figure's own line, or to the
// other edge where it would cover what the reader points at. The rest of
// the module needs a page, and is held in e2e/learn-taps.test.ts.

import { test } from "node:test";
import assert from "node:assert/strict";
import { barEdge } from "../src/learn/readbar.js";

const HIGH = 800;
const BAR = 70;
/** A line below the window and one above it, and a place `y` px down the window. */
const BELOW = { top: 900, bottom: 946 };
const ABOVE = { top: -400, bottom: -354 };
const at = (y: number) => ({ top: y, bottom: y });

test("the bar goes to the edge on the side of the figure's own line", () => {
  assert.equal(barEdge(BELOW, HIGH, BAR, null), "bottom");
  assert.equal(barEdge(ABOVE, HIGH, BAR, null), "top");
  assert.equal(barEdge(BELOW, HIGH, BAR, at(300)), "bottom");
  assert.equal(barEdge(ABOVE, HIGH, BAR, at(300)), "top");
  assert.equal(barEdge({ top: 770, bottom: 816 }, HIGH, BAR, null), "bottom", "a line cut by the window's lower edge is below");
  assert.equal(barEdge({ top: -10, bottom: 36 }, HIGH, BAR, null), "top", "and one cut by the upper edge is above");
});

test("the bar goes to the other edge where it would cover what the reader points at", () => {
  assert.equal(barEdge(BELOW, HIGH, BAR, at(790)), "top");
  assert.equal(barEdge(ABOVE, HIGH, BAR, at(10)), "bottom");
  // A little room is left between them: 20 px.
  assert.equal(barEdge(BELOW, HIGH, BAR, at(HIGH - BAR - 20)), "bottom");
  assert.equal(barEdge(BELOW, HIGH, BAR, at(HIGH - BAR - 19)), "top");
  assert.equal(barEdge(ABOVE, HIGH, BAR, at(BAR + 20)), "top");
  assert.equal(barEdge(ABOVE, HIGH, BAR, at(BAR + 19)), "bottom");
});

test("in a window too low for both, the bar stays on the side of the line", () => {
  assert.equal(barEdge(BELOW, 100, BAR, at(50)), "bottom");
  assert.equal(barEdge(ABOVE, 100, BAR, at(50)), "top");
});
