// One move of a figure, with no page: the share of it done, and the
// steps it calls, with a stand-in for the browser's frames.

import { test } from "node:test";
import assert from "node:assert/strict";
import { move, share } from "../src/learn/tween.js";

test("the share of a move is linear between its start and its end, and clamped outside", () => {
  assert.equal(share(0, 400), 0);
  assert.equal(share(100, 400), 0.25);
  assert.equal(share(200, 400), 0.5);
  assert.equal(share(400, 400), 1);
  assert.equal(share(900, 400), 1);
  assert.equal(share(-50, 400), 0);
});

test("a move of no length is done at once", () => {
  for (const ms of [0, -5, Number.NaN]) assert.equal(share(123, ms), 1);
  assert.equal(share(0, 0), 1);
});

test("a move of no length calls step(1) and done at once, and asks the browser for no frame", () => {
  // Node has no requestAnimationFrame: a move that asked for one would throw.
  assert.equal(typeof (globalThis as { requestAnimationFrame?: unknown }).requestAnimationFrame, "undefined");
  const calls: string[] = [];
  const m = move(0, (t) => calls.push(`step ${t}`), () => true, () => calls.push("done"));
  assert.deepEqual(calls, ["step 1", "done"]);
  m.stop();
  assert.deepEqual(calls, ["step 1", "done"]);
});

/** A stand-in for the browser's frames: callbacks wait until `frame` runs them at a time. */
function frames(): { frame(now: number): void; waiting(): number; restore(): void } {
  let queue = new Map<number, (now: number) => void>();
  let next = 1;
  const g = globalThis as { requestAnimationFrame?: (cb: (now: number) => void) => number; cancelAnimationFrame?: (h: number) => void };
  g.requestAnimationFrame = (cb) => {
    queue.set(next, cb);
    return next++;
  };
  g.cancelAnimationFrame = (h) => void queue.delete(h);
  return {
    frame(now) {
      const due = queue;
      queue = new Map();
      for (const cb of due.values()) cb(now);
    },
    waiting: () => queue.size,
    restore() {
      delete g.requestAnimationFrame;
      delete g.cancelAnimationFrame;
    },
  };
}

test("a move steps from 0 to 1 over its length, one step a frame, then calls done", () => {
  const f = frames();
  try {
    const steps: number[] = [];
    let done = 0;
    move(200, (t) => steps.push(t), () => true, () => done++);
    assert.deepEqual(steps, [], "nothing happens before the first frame");
    f.frame(1000);
    f.frame(1050);
    f.frame(1100);
    assert.equal(done, 0);
    f.frame(1250);
    assert.deepEqual(steps, [0, 0.25, 0.5, 1]);
    assert.equal(done, 1);
    assert.equal(f.waiting(), 0, "an ended move asks for no more frames");
  } finally {
    f.restore();
  }
});

test("a stopped move takes no more steps, and a figure taken off the page ends its move", () => {
  const f = frames();
  try {
    const steps: number[] = [];
    const m = move(200, (t) => steps.push(t));
    f.frame(0);
    m.stop();
    f.frame(100);
    assert.deepEqual(steps, [0]);
    assert.equal(f.waiting(), 0);

    let alive = true;
    let done = 0;
    const gone: number[] = [];
    move(200, (t) => gone.push(t), () => alive, () => done++);
    f.frame(0);
    alive = false;
    f.frame(100);
    f.frame(300);
    assert.deepEqual(gone, [0]);
    assert.equal(done, 0);
    assert.equal(f.waiting(), 0);
  } finally {
    f.restore();
  }
});
