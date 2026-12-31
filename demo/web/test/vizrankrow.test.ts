// Places and orders of a ranked list, with ties and with nothing to compare.
import assert from "node:assert/strict";
import { test } from "node:test";
import { firsts, fixed, lead, orderOf, placesOf, readingKeys, shareOf } from "../src/viz/rankrow.js";

test("equal scores share a place, keep the order they came in, and the next place is skipped", () => {
  const scores = [0.6822, 1, 0.6822, 0.5];
  assert.deepEqual(placesOf(scores), [2, 1, 2, 4]);
  assert.deepEqual(orderOf(scores), [1, 0, 2, 3]);
  assert.deepEqual(firsts([0.3, 0.9, 0.9]), [1, 2]);
});

test("the lead is over the next lower score, and there is none when all are equal", () => {
  assert.equal(lead([0.5, 0.9, 0.9]), 0.4);
  assert.equal(lead([0.7, 0.7]), null);
  assert.equal(lead([0.7]), null);
});

test("a bar stays on its track", () => {
  assert.deepEqual([shareOf(-0.1, 1), shareOf(0.25, 1), shareOf(3, 2), shareOf(1, 0)], [0, 0.25, 1, 0]);
});

test("a number that rounds to zero has no minus sign, and any other keeps its own", () => {
  assert.deepEqual([fixed(-0.00001, 4), fixed(-0, 3), fixed(-0.0333, 4), fixed(0.12345, 3)], ["0.0000", "0.000", "-0.0333", "0.123"]);
});

test("readingKeys includes table-only rows beyond the top frames so room is reserved for every row", () => {
  const row = (key: number) => ({ key, place: "1", words: [{ text: `t${key}` }], note: "", bar: [], score: "0.5" });
  const frames = [{ says: ["frame 1"], rows: [row(1), row(2)] }];
  const tableRows = [{ key: 1 }, { key: 2 }, { key: 11 }, { key: 42 }];
  assert.deepEqual(readingKeys(frames, tableRows), [1, 2, 11, 42]);
});
