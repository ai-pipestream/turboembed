// Where the sentences of a text sit on the lane of the chunking figures
// (viz/cutlane.ts): the lane spans its width, blocks are as wide as
// their tokens, never narrower than the floor, and a paragraph's gap is
// wider than a gap inside one.

import { test } from "node:test";
import assert from "node:assert/strict";
import { GAP, MIN_BLOCK, WIDE_GAP, lane, tokensToX } from "../src/viz/cutlane.js";

const near = (got: number, want: number, eps = 1e-9, what = "") => assert.ok(Math.abs(got - want) <= eps, `${what} ${got} is not ${want}`);
const TOKENS = [15, 13, 16, 16, 7, 12, 14, 17, 7, 15, 13, 10, 8, 13, 14, 12, 11];
const WIDE = TOKENS.map((_, i) => [3, 7, 11].includes(i));

test("the lane spans exactly its width, from 0", () => {
  for (const width of [120, 333.3, 640, 2000]) {
    const l = lane(TOKENS, WIDE, width);
    near(l.x[0], 0);
    near(l.x[16] + l.w[16], width, 1e-9, `width ${width}`);
    near(l.gap[16], width);
  }
});

test("blocks are proportional to their tokens once the gaps are taken out", () => {
  const l = lane(TOKENS, WIDE, 640);
  const gaps = 13 * GAP + 3 * WIDE_GAP;
  near(l.scale, (640 - gaps) / 213);
  TOKENS.forEach((t, i) => near(l.w[i], t * l.scale, 1e-9, `sentence ${i + 1}`));
});

test("a paragraph's gap is wider than a gap inside one, and each gap's middle is between its blocks", () => {
  const l = lane(TOKENS, WIDE, 640);
  for (let i = 0; i < 16; i++) {
    const g = l.x[i + 1] - (l.x[i] + l.w[i]);
    near(g, WIDE[i] ? WIDE_GAP : GAP, 1e-9, `gap ${i + 1}`);
    near(l.gap[i], l.x[i] + l.w[i] + g / 2);
  }
});

test("a sentence is never narrower than the floor, and the rest share what is left in proportion", () => {
  const tokens = [1, 200, 1, 50];
  const l = lane(tokens, [false, true, false, false], 200);
  assert.equal(l.w[0], MIN_BLOCK);
  assert.equal(l.w[2], MIN_BLOCK);
  near(l.w[1] / l.w[3], 4);
  near(l.x[3] + l.w[3], 200);
  for (const w of l.w) assert.ok(w >= MIN_BLOCK);
});

test("a lane too narrow for its gaps shrinks them and still spans its width", () => {
  const tokens = new Array(40).fill(1);
  const l = lane(tokens, tokens.map(() => true), 200);
  near(l.x[39] + l.w[39], 200);
  for (const w of l.w) assert.ok(w >= MIN_BLOCK - 1e-9);
});

test("tokensToX walks the blocks, skipping the gaps, and goes on past the end at the lane's scale", () => {
  const l = lane(TOKENS, WIDE, 640);
  assert.equal(tokensToX(l, 0), 0);
  near(tokensToX(l, 15), l.x[0] + l.w[0]);
  near(tokensToX(l, 64), l.x[4] + 4 * l.scale, 1e-9, "64 tokens is 4 into sentence 5");
  near(tokensToX(l, 213), 640);
  near(tokensToX(l, 223), 640 + 10 * l.scale);
  assert.deepEqual(lane([], [], 100), { x: [], w: [], gap: [], scale: 0 });
});
