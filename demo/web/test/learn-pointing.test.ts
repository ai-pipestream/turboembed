// What a mouse points at, a finger taps (learn/pointing.ts): a mouse reads
// a part while it is over it, a finger reads the part it taps and leaves
// the reading there, and a finger that scrolls reads nothing. The page
// here is an EventTarget that stands for `document`, set before the module
// loads, since the module listens to it from then on.

import { test } from "node:test";
import assert from "node:assert/strict";

const page = new EventTarget();
Object.assign(globalThis, { document: page });
const { onTap, pointAt, pointIn, resting, rests, stray } = await import("../src/learn/pointing.js");
const { rowWalk } = await import("../src/learn/rowwalk.js");

/** A pointer event of `kind` at (`x`, `y`). */
function pointer(type: string, kind: string, x = 0, y = 0): PointerEvent {
  return Object.assign(new Event(type), { pointerType: kind, clientX: x, clientY: y }) as unknown as PointerEvent;
}

/** Sends `part` an event as the page would: the document hears a move or a press first. */
function send(part: EventTarget, type: string, kind: string, x = 0, y = 0): void {
  if (type === "pointermove" || type === "pointerdown") page.dispatchEvent(pointer(type, kind, x, y));
  part.dispatchEvent(pointer(type, kind, x, y));
}

/** A finger's or a pen's tap, in the order a browser sends its events. */
function tap(part: EventTarget, kind: string, x = 0, y = 0): void {
  for (const type of ["pointerenter", "pointerdown", "pointerup", "pointerleave", "click"]) send(part, type, kind, x, y);
}

const as = (part: EventTarget): GlobalEventHandlers => part as unknown as GlobalEventHandlers;

test("an event at the place its pointer last moved to is the page moving under it", () => {
  assert.equal(resting(undefined, 10, 20), false, "nothing is known of a pointer that has not moved yet");
  assert.equal(resting([10, 20], 10, 20), true);
  assert.equal(resting([10, 20], 10, 21), false);
  assert.equal(resting([10, 20], 11, 20), false);
  send(new EventTarget(), "pointermove", "mouse", 30, 40);
  assert.equal(rests(pointer("pointerenter", "mouse", 30, 40)), true);
  assert.equal(rests(pointer("pointerenter", "mouse", 31, 40)), false);
  assert.equal(rests(pointer("pointerenter", "pen", 30, 40)), false, "each kind of pointer has its own place");
});

test("a mouse reads a part while it is over it", () => {
  const part = new EventTarget();
  const said: string[] = [];
  pointAt(as(part), () => said.push("read"), () => said.push("leave"));
  send(part, "pointerenter", "mouse", 1, 1);
  send(part, "pointermove", "mouse", 2, 1);
  assert.deepEqual(said, ["read"], "a part read as a whole is read once, as the mouse comes");
  send(part, "pointerdown", "mouse", 2, 1);
  send(part, "click", "mouse", 2, 1);
  assert.deepEqual(said, ["read"], "a click reads nothing that the mouse has not");
  send(part, "pointerleave", "mouse", 9, 9);
  assert.deepEqual(said, ["read", "leave"]);
});

test("a finger reads the part it taps, once, and the reading stays when it lifts", () => {
  const part = new EventTarget();
  const said: string[] = [];
  pointAt(as(part), () => said.push("read"), () => said.push("leave"));
  tap(part, "touch");
  assert.deepEqual(said, ["read"]);
});

test("a finger that scrolls the page reads nothing, and a click that comes later is none of its taps", () => {
  const part = new EventTarget();
  const said: string[] = [];
  pointIn(as(part), () => said.push("read"), () => said.push("leave"));
  for (const type of ["pointerenter", "pointerdown", "pointermove", "pointercancel", "pointerleave"]) send(part, type, "touch", 5, 5);
  part.dispatchEvent(new Event("click"));
  assert.deepEqual(said, []);
});

test("an area hears where the mouse is each time it moves, and where the finger pressed", () => {
  const area = new EventTarget();
  const said: string[] = [];
  pointIn(as(area), (e) => said.push(`${e.clientX},${e.clientY}`), () => said.push("leave"));
  send(area, "pointermove", "mouse", 1, 2);
  send(area, "pointermove", "mouse", 3, 4);
  send(area, "pointerleave", "mouse", 9, 9);
  send(area, "pointerdown", "touch", 5, 6);
  // The browser may give the click to something near the finger.
  send(area, "click", "touch", 50, 60);
  assert.deepEqual(said, ["1,2", "3,4", "leave", "5,6"]);
});

test("a pen reads as a mouse does while it hovers, and what it taps stays when it is gone", () => {
  const part = new EventTarget();
  const said: string[] = [];
  pointAt(as(part), () => said.push("read"), () => said.push("leave"));
  tap(part, "pen", 7, 7);
  assert.deepEqual(said, ["read", "leave", "read"]);
});

test("a tap can do something else than a mouse, or nothing where the caller has a click of its own", () => {
  const [other, own] = [new EventTarget(), new EventTarget()];
  const said: string[] = [];
  pointAt(as(other), () => said.push("over"), () => said.push("leave"), () => said.push("tap"));
  pointAt(as(own), () => said.push("over"), () => said.push("leave"), null);
  tap(other, "touch");
  tap(own, "touch");
  assert.deepEqual(said, ["tap"]);
  const alone = new EventTarget();
  onTap(as(alone), () => said.push("alone"));
  tap(alone, "mouse");
  tap(alone, "touch");
  assert.deepEqual(said, ["tap", "alone"], "onTap hears fingers and pens, and no mouse");
});

test("a mouse left at rest reads nothing while the reader scrolls with a finger, and reads again when it moves", () => {
  const part = new EventTarget();
  const said: string[] = [];
  pointAt(as(part), () => said.push("read"), () => said.push("leave"));
  send(new EventTarget(), "pointermove", "mouse", 100, 500);
  send(part, "pointerenter", "mouse", 100, 500);
  assert.deepEqual(said, ["read"], "a page scrolled with the wheel moves under the mouse, and the part under it is read");
  send(part, "pointerdown", "touch", 200, 420);
  send(part, "click", "touch", 200, 420);
  assert.deepEqual(said, ["read", "read"]);
  assert.equal(stray(pointer("pointerleave", "mouse", 100, 500)), true);
  send(part, "pointerleave", "mouse", 100, 500);
  send(part, "pointerenter", "mouse", 100, 500);
  assert.deepEqual(said, ["read", "read"], "what the finger tapped stays");
  send(part, "pointerleave", "mouse", 101, 500);
  assert.deepEqual(said, ["read", "read", "leave"]);
});

/** A table's box or a row of it, as far as learn/rowwalk.ts uses them. */
class Part extends EventTarget {
  removeAttribute(): void {}
  contains(other: unknown): boolean {
    return other === this;
  }
}

test("a row of a new table that comes under a mouse at rest is read once the mouse moves", () => {
  send(new EventTarget(), "pointerdown", "mouse", 5, 6);
  const [box, row] = [new Part(), new Part()];
  const said: (number | null)[] = [];
  rowWalk(box as unknown as HTMLElement, [row] as unknown as HTMLElement[], (i) => said.push(i));
  /** An event on the row, as it reaches the box. */
  const over = (type: string, x: number, y: number): void => {
    const e = pointer(type, "mouse", x, y);
    if (type === "pointermove") page.dispatchEvent(pointer(type, "mouse", x, y));
    Object.defineProperty(e, "target", { value: row });
    box.dispatchEvent(e);
  };
  over("pointerover", 5, 6);
  assert.deepEqual(said, [], "the page put the row there, not the reader");
  over("pointermove", 6, 6);
  assert.deepEqual(said, [0], "the first move may stay inside the row");
  over("pointermove", 7, 6);
  assert.deepEqual(said, [0]);
});
