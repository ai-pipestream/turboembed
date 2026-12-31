// The cat of `run recall`: it has exactly the squares it is asked for,
// in the order in which an index that shrinks keeps them.

import { test } from "node:test";
import assert from "node:assert/strict";
import { cat, type Square } from "../src/viz/cat.js";

const key = (s: Square): string => `${s.col} ${s.row}`;
/** How many of some squares belong to each part. */
const parts = (squares: readonly Square[]): Record<string, number> => {
  const out: Record<string, number> = {};
  for (const s of squares) out[s.part] = (out[s.part] ?? 0) + 1;
  return out;
};

test("a cat has exactly the squares it is asked for, each in a place of its own on its grid", () => {
  for (const [count, grin] of [[1, 1], [2, 1], [7, 1], [40, 3], [361, 12], [1172, 37], [1393, 44], [1500, 47]]) {
    const c = cat(count, grin);
    assert.equal(c.squares.length, count);
    assert.equal(new Set(c.squares.map(key)).size, count, `${count} squares, and two of them in one place`);
    assert.ok(c.squares.every((s) => s.col >= 0 && s.col < c.cols && s.row >= 0 && s.row < c.rows));
    assert.ok([0, c.cols - 1].every((col) => c.squares.some((s) => s.col === col)), "the grid is no wider than the cat");
    assert.equal(parts(c.squares).grin, grin);
  }
  assert.deepEqual(cat(0, 0), { squares: [], cols: 0, rows: 0 });
});

test("the grin is kept longest, then the eyes, and the tail goes first", () => {
  // The index of Alice's Adventures in Wonderland, one square for 1,024 bytes.
  const { squares } = cat(1393, 44);
  assert.deepEqual(parts(squares.slice(0, 44)), { grin: 44 });
  // With the vectors of 40 candidates, 40 squares more, the eyes are back.
  const eyes = parts(squares.slice(44, 84));
  assert.deepEqual(Object.keys(eyes).sort(), ["eye", "pupil"]);
  // The iris first: a pupil alone is not seen on the page of the dark scheme.
  assert.deepEqual(Object.keys(parts(squares.slice(44, 54))), ["eye"]);
  // A quarter of the squares, int8, is the head: nothing of it is right of the ears.
  const head = squares.slice(0, 349);
  const right = Math.max(...head.map((s) => s.col));
  const body = squares.slice(349).filter((s) => s.col > right);
  assert.ok(body.length > 0.8 * (1393 - 349), `${body.length} of the other squares are right of the head`);
  const last = squares.slice(-20);
  assert.ok(last.every((s) => s.col > right && s.row < 12), "the last squares are the tip of the tail, high on the right");
});

test("the face is the same on both sides", () => {
  const { squares } = cat(1393, 44);
  const head = squares.slice(0, 300);
  // The middle of the face is the middle of the grin.
  const grin = head.slice(0, 44).map((s) => s.col);
  const middle = Math.min(...grin) + Math.max(...grin);
  const of = new Map(head.map((s) => [key(s), s.part]));
  const odd = head.filter((s) => of.get(`${middle - s.col} ${s.row}`) !== s.part);
  assert.ok(odd.length <= 4, `${odd.length} squares have no twin of the same part on the other side`);
});
