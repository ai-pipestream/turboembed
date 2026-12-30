// What the strip of `run cuts` (learn/cutstrip.ts) reads where the reader
// points and where its keys go: a post reads the sentence it follows,
// inside a paragraph as at its end, and the keys walk the sentences and
// then the chunks of each row, never past either end.

import { test } from "node:test";
import assert from "node:assert/strict";
import { sentenceAt, stepStop, stops, type Pointed } from "../src/learn/cutstrip.js";
import { lane } from "../src/viz/cutlane.js";

const TOKENS = [15, 13, 16, 16, 7, 12, 14, 17, 7, 15, 13, 10, 8, 13, 14, 12, 11];
const WIDE = TOKENS.map((_, i) => [3, 7, 11].includes(i));

test("each sentence's block reads that sentence, from its left edge to its right", () => {
  const l = lane(TOKENS, WIDE, 640);
  TOKENS.forEach((_, i) => {
    for (const x of [l.x[i], l.x[i] + l.w[i] / 2, l.x[i] + l.w[i]]) assert.equal(sentenceAt(l, x), i, `x ${x} in sentence ${i + 1}`);
  });
});

test("the post after sentence i reads sentence i, inside a paragraph as at its end", () => {
  for (const width of [240, 640, 1200]) {
    const l = lane(TOKENS, WIDE, width);
    for (let i = 0; i < TOKENS.length - 1; i++) {
      // The stem is 2.5 wide, centred on the gap's middle.
      for (const x of [l.gap[i] - 1.25, l.gap[i], l.gap[i] + 1.25]) assert.equal(sentenceAt(l, x), i, `width ${width}, the post after sentence ${i + 1} at x ${x}`);
    }
  }
});

test("a point before the lane reads the first sentence, and one past it the last", () => {
  const l = lane(TOKENS, WIDE, 640);
  assert.equal(sentenceAt(l, -30), 0);
  assert.equal(sentenceAt(l, 10_000), TOKENS.length - 1);
  assert.equal(sentenceAt(lane([5], [false], 100), 50), 0);
});

/** Presses `keys` from no cursor and gives each stop reached, as `s3` or `fill 2` (counted from 1). */
function walk(all: Pointed[], keys: string[]): string[] {
  let at: Pointed | null = null;
  return keys.map((key) => {
    const next = stepStop(all, at, key);
    if (next === undefined) return "none";
    at = next;
    return next.kind === "sentence" ? `s${next.i + 1}` : `${next.row} ${next.k + 1}`;
  });
}

test("the keys walk the sentences, then the greedy chunks, then the optimal ones, and stop at the last", () => {
  const all = stops(3, 2, 2);
  assert.deepEqual(walk(all, ["Home", "ArrowRight", "ArrowRight", "ArrowRight", "ArrowRight", "ArrowRight", "ArrowRight", "ArrowRight"]), ["s1", "s2", "s3", "fill 1", "fill 2", "best 1", "best 2", "best 2"]);
  assert.deepEqual(walk(all, ["End", "ArrowRight", "ArrowLeft", "ArrowLeft", "Home", "ArrowLeft"]), ["s3", "fill 1", "s3", "s2", "s1", "s1"]);
  // From no cursor, either arrow key starts at the first sentence.
  assert.deepEqual(walk(all, ["ArrowLeft"]), ["s1"]);
  assert.deepEqual(walk(all, ["ArrowRight"]), ["s1"]);
  assert.deepEqual(walk(all, ["Enter", "a", "PageDown"]), ["none", "none", "none"]);
  // As on any slider, Up goes on as Right does and Down back as Left does, so neither scrolls the page.
  assert.deepEqual(walk(all, ["ArrowUp", "ArrowUp", "ArrowUp", "ArrowUp", "ArrowDown", "ArrowDown"]), ["s1", "s2", "s3", "fill 1", "s3", "s2"]);
});

test("with the server's row alone, the keys go from the last sentence to its chunks", () => {
  const all = stops(2, 0, 3);
  assert.deepEqual(walk(all, ["End", "ArrowRight", "ArrowRight", "ArrowRight", "ArrowRight"]), ["s2", "best 1", "best 2", "best 3", "best 3"]);
});

test("a chunk that is gone after the budget moved counts as the last stop", () => {
  const all = stops(2, 1, 1);
  const gone: Pointed = { kind: "chunk", row: "fill", k: 4 };
  assert.deepEqual(stepStop(all, gone, "ArrowLeft"), { kind: "chunk", row: "fill", k: 0 });
  assert.deepEqual(stepStop(all, gone, "ArrowRight"), { kind: "chunk", row: "best", k: 0 });
  assert.equal(stepStop([], null, "Home"), undefined);
});
