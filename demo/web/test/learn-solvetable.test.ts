// The figure of `run solve` (learn/solvetable.ts) apart from the page:
// the width it is drawn at, so every cell has room for its number, and
// where its keys go across the cells and then the candidate chunks.

import { test } from "node:test";
import assert from "node:assert/strict";
import { solveKey, solveWidth, type Aim } from "../src/learn/solvetable.js";
import { lane } from "../src/viz/cutlane.js";

const TOKENS = [15, 13, 16, 16, 7, 12, 14, 17, 7, 15, 13, 10, 8, 13, 14, 12, 11];
const WIDE = TOKENS.map((_, i) => [3, 7, 11].includes(i));
const narrowest = (tokens: number[], wide: boolean[], w: number): number => Math.min(...lane(tokens, wide, w - 16).w);

test("on a phone's width the picture is drawn wider, so the narrowest cell still has room for its number", () => {
  const w = solveWidth(TOKENS, WIDE, 358);
  assert.ok(w > 358, `drawn at ${w}`);
  assert.ok(narrowest(TOKENS, WIDE, w) >= 14, `the narrowest cell is ${narrowest(TOKENS, WIDE, w)}`);
  // A box wide enough is used as it is.
  assert.equal(solveWidth(TOKENS, WIDE, 2000), 2000);
});

test("three copies of the story and a heading of few tokens get room too", () => {
  const three = [...TOKENS, ...TOKENS, ...TOKENS];
  const wide3 = [...WIDE, ...WIDE, ...WIDE];
  for (const box of [358, 660]) assert.ok(narrowest(three, wide3, solveWidth(three, wide3, box)) >= 14, `51 sentences in a box of ${box}`);
  const heading = [5, ...TOKENS];
  const wideH = [true, ...WIDE];
  assert.ok(narrowest(heading, wideH, solveWidth(heading, wideH, 660)) >= 14);
});

const name = (a: Aim | null | undefined): string => (a === undefined ? "none" : a === null ? "null" : a.kind === "cell" ? `c${a.i + 1}` : `t${a.k + 1}`);

test("the keys walk the cells, then the frame's candidate chunks, and stop at either end", () => {
  let at: Aim | null = null;
  const walk = (keys: string[], tried: number): string[] =>
    keys.map((key) => {
      const next = solveKey(3, tried, at, key);
      if (next !== undefined) at = next;
      return name(next);
    });
  assert.deepEqual(walk(["ArrowRight", "ArrowRight", "ArrowRight", "ArrowRight", "ArrowRight", "ArrowRight"], 2), ["c1", "c2", "c3", "t1", "t2", "t2"]);
  assert.deepEqual(walk(["ArrowDown", "ArrowLeft", "End", "Home", "ArrowLeft", "ArrowUp"], 2), ["t1", "c3", "c3", "c1", "c1", "c2"]);
  at = null;
  assert.deepEqual(walk(["End", "ArrowRight"], 0), ["c3", "c3"], "a frame with no candidates ends at the last cell");
  assert.deepEqual(walk(["Enter", "PageUp"], 2), ["none", "none"]);
  assert.equal(solveKey(0, 0, null, "Home"), undefined);
});
