// The page's desk (learn/desk.ts): what one block saves for the blocks
// after it, by name, while the page is open.

import { test } from "node:test";
import assert from "node:assert/strict";
import { clear, keep, kept, missing, watch } from "../src/learn/desk.js";

test("keep puts bytes under a name, kept gives them back, and a name nobody kept gives nothing", () => {
  clear();
  assert.equal(kept("journey.graph"), undefined);
  keep("journey.graph", new Uint8Array([0x54, 0x47, 0x52, 0x46]));
  assert.deepEqual([...kept("journey.graph")!], [0x54, 0x47, 0x52, 0x46]);
  assert.equal(kept("other.graph"), undefined);
  // A second keep replaces the first.
  keep("journey.graph", new Uint8Array([1, 2]));
  assert.deepEqual([...kept("journey.graph")!], [1, 2]);
});

test("keep copies the bytes: a change to the caller's array after the keep is not kept", () => {
  clear();
  const bytes = new Uint8Array([3, 2, 1]);
  keep("journey.graph", bytes);
  bytes[0] = 99;
  assert.deepEqual([...kept("journey.graph")!], [3, 2, 1]);
  assert.notEqual(kept("journey.graph"), bytes);
  // A view into a larger buffer keeps its own bytes only.
  const big = new Uint8Array([9, 8, 7, 6, 5]);
  keep("part", big.subarray(1, 3));
  assert.deepEqual([...kept("part")!], [8, 7]);
  assert.equal(kept("part")!.buffer.byteLength, 2);
});

test("watch tells each keep under its name, not under another, until it is stopped", () => {
  clear();
  let told = 0;
  let other = 0;
  const stop = watch("journey.graph", () => told++);
  watch("ranges", () => other++);
  keep("journey.graph", new Uint8Array([1]));
  keep("journey.graph", new Uint8Array([2]));
  assert.equal(told, 2);
  assert.equal(other, 0);
  // The watcher is told after the bytes are kept, so it reads the new ones.
  let seen: number[] = [];
  const stopSeen = watch("journey.graph", () => (seen = [...kept("journey.graph")!]));
  keep("journey.graph", new Uint8Array([7, 7]));
  assert.deepEqual(seen, [7, 7]);
  stopSeen();
  stop();
  keep("journey.graph", new Uint8Array([3]));
  assert.equal(told, 3);
  assert.deepEqual(seen, [7, 7]);
  // Stopping twice does nothing more: no watcher comes back, and none other goes.
  stop();
  let still = 0;
  watch("journey.graph", () => still++);
  keep("journey.graph", new Uint8Array([4]));
  assert.deepEqual([told, still, seen], [3, 1, [7, 7]]);
});

test("missing says to run the first block, by the name it saves", () => {
  assert.equal(missing("journey.graph"), "Run the first block of this lesson first. This block sends what that block saves as journey.graph.");
});

test("clear forgets the bytes and the watchers", () => {
  clear();
  let told = 0;
  watch("journey.graph", () => told++);
  keep("journey.graph", new Uint8Array([1]));
  clear();
  assert.equal(kept("journey.graph"), undefined);
  keep("journey.graph", new Uint8Array([2]));
  assert.equal(told, 1);
  clear();
});
