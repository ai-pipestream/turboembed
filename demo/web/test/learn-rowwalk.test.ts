// A table is one Tab stop (learn/rowwalk.ts): the rows give up their own
// stops, and the keys on the scroll box walk them, never past either end,
// with Escape and leaving the box letting go. A mouse reads the row it is
// over, and a finger the row it taps.

import { test } from "node:test";
import assert from "node:assert/strict";
import { rowWalk, walkKey, type By } from "../src/learn/rowwalk.js";

test("the keys walk the rows one at a time, never past either end", () => {
  assert.equal(walkKey(3, null, "ArrowDown"), 0);
  assert.equal(walkKey(3, null, "ArrowUp"), 0);
  assert.equal(walkKey(3, 0, "ArrowDown"), 1);
  assert.equal(walkKey(3, 2, "ArrowDown"), 2);
  assert.equal(walkKey(3, 0, "ArrowUp"), 0);
  assert.equal(walkKey(3, 1, "Home"), 0);
  assert.equal(walkKey(3, null, "End"), 2);
});

test("Escape lets go of a row, and goes on to the page when no row is walked to; other keys are not taken", () => {
  assert.equal(walkKey(3, 1, "Escape"), null);
  assert.equal(walkKey(3, null, "Escape"), undefined);
  for (const key of ["ArrowLeft", "ArrowRight", "Enter", " ", "Tab", "a"]) assert.equal(walkKey(3, 1, key), undefined, key);
  assert.equal(walkKey(0, null, "ArrowDown"), undefined);
});

/** An element as far as the walk uses it. */
class Fake extends EventTarget {
  attrs = new Map<string, string>([["tabindex", "0"]]);
  seen = 0;
  removeAttribute(name: string): void {
    this.attrs.delete(name);
  }
  scrollIntoView(): void {
    this.seen++;
  }
  /** A row holds itself and nothing else. */
  contains(other: unknown): boolean {
    return other === this;
  }
}

/** Sends `box` a pointer event of `kind` that happened on `target`, one of its rows or something else in it. */
function pointer(box: Fake, type: string, target: Fake, kind = "mouse", x = 0): void {
  const e = Object.assign(new Event(type), { pointerType: kind, clientX: x, clientY: 0 });
  Object.defineProperty(e, "target", { value: target });
  box.dispatchEvent(e);
}

/** A finger's tap on `target`. */
function tap(box: Fake, target: Fake): void {
  for (const type of ["pointerover", "pointerdown", "pointerup", "click"]) pointer(box, type, target, "touch");
}

function press(box: Fake, key: string, held: { altKey?: boolean; ctrlKey?: boolean; metaKey?: boolean } = {}): boolean {
  const e = Object.assign(new Event("keydown", { cancelable: true }), held);
  Object.defineProperty(e, "key", { value: key });
  box.dispatchEvent(e);
  return e.defaultPrevented;
}

test("the rows lose their Tab stops; the box's keys point at each row, scroll it into view and let go", () => {
  const box = new Fake();
  const rows = [new Fake(), new Fake(), new Fake()];
  const said: (number | null)[] = [];
  const walk = rowWalk(box as unknown as HTMLElement, rows as unknown as HTMLElement[], (i) => said.push(i));
  assert.ok(rows.every((r) => !r.attrs.has("tabindex")), "no row is a Tab stop");
  assert.equal(walk.at(), null);
  assert.equal(press(box, "ArrowDown"), true);
  assert.equal(press(box, "ArrowDown"), true);
  assert.equal(press(box, "End"), true);
  assert.equal(press(box, "ArrowDown"), true);
  assert.equal(walk.at(), 2);
  assert.equal(press(box, "ArrowLeft"), false, "a key the walk does not take goes on");
  assert.equal(press(box, "Escape"), true);
  assert.equal(press(box, "Escape"), false, "with no row walked to, Escape goes on");
  assert.deepEqual(said, [0, 1, 2, 2, null]);
  assert.deepEqual(rows.map((r) => r.seen), [1, 1, 2]);
  press(box, "Home");
  box.dispatchEvent(new Event("blur"));
  assert.deepEqual(said.slice(-2), [0, null], "leaving the box lets go");
  assert.equal(walk.at(), null);
  // A table filled again: the new rows lose their stops too, and the walk starts over.
  const again = [new Fake(), new Fake()];
  walk.rows(again as unknown as HTMLElement[]);
  assert.ok(again.every((r) => !r.attrs.has("tabindex")));
  press(box, "End");
  assert.equal(walk.at(), 1);
});

test("a key with Alt, Control or the Windows key is the browser's own", () => {
  const { box, said, walk } = table();
  press(box, "ArrowDown");
  for (const held of [{ altKey: true }, { ctrlKey: true }, { metaKey: true }])
    for (const key of ["ArrowDown", "Home", "End", "Escape"]) assert.equal(press(box, key, held), false, key);
  assert.deepEqual([walk.at(), said], [0, [[0, "keys"]]]);
});

/** A box of three rows with its walk, and what was said of them. */
function table(): { box: Fake; rows: Fake[]; said: [number | null, By][]; walk: ReturnType<typeof rowWalk> } {
  const box = new Fake();
  const rows = [new Fake(), new Fake(), new Fake()];
  const said: [number | null, By][] = [];
  const walk = rowWalk(box as unknown as HTMLElement, rows as unknown as HTMLElement[], (i, by) => said.push([i, by]));
  return { box, rows, said, walk };
}

test("a mouse reads the row it is over, and nothing over the table's head or outside it", () => {
  const { box, rows, said } = table();
  const head = new Fake();
  pointer(box, "pointerover", head);
  assert.deepEqual(said, [], "no row was read, so there is none to let go");
  pointer(box, "pointerover", rows[1]);
  pointer(box, "pointerover", rows[1]);
  assert.deepEqual(said, [[1, "over"]], "from one cell of a row to the next says nothing new");
  pointer(box, "pointerover", rows[2]);
  pointer(box, "pointerover", head);
  pointer(box, "pointerover", rows[0]);
  pointer(box, "pointerleave", box);
  assert.deepEqual(said.slice(1), [[2, "over"], [null, "over"], [0, "over"], [null, "over"]]);
});

test("a mouse that leaves the table gives back the row the keys walked to", () => {
  const { box, rows, said } = table();
  press(box, "ArrowDown");
  pointer(box, "pointerover", rows[2]);
  pointer(box, "pointerleave", box);
  assert.deepEqual(said, [[0, "keys"], [2, "over"], [0, "keys"]]);
});

test("a tapped row is read once and stays; the keys go on from it, and Escape lets it go", () => {
  const { box, rows, said, walk } = table();
  tap(box, rows[1]);
  assert.deepEqual(said, [[1, "tap"]]);
  assert.equal(walk.at(), null, "no key has walked to it");
  press(box, "ArrowDown");
  assert.deepEqual(said.at(-1), [2, "keys"]);
  press(box, "Escape");
  press(box, "ArrowDown");
  assert.deepEqual(said.slice(-2), [[null, "keys"], [0, "keys"]], "after Escape the walk starts at the first row");
  press(box, "Escape");
  tap(box, rows[2]);
  assert.equal(press(box, "Escape"), true);
  assert.deepEqual(said.at(-1), [null, "tap"]);
  assert.equal(press(box, "Escape"), false, "nothing is left to let go");
});

test("a tap elsewhere takes the focus from the table and leaves the tapped row read", () => {
  const { box, rows, said } = table();
  tap(box, rows[1]);
  box.dispatchEvent(new Event("blur"));
  assert.deepEqual(said, [[1, "tap"]]);
  press(box, "ArrowDown");
  assert.deepEqual(said.at(-1), [0, "keys"], "the keys start over when the focus comes back");
});

test("the keys go on from a row clicked with a mouse, and a table filled again starts over", () => {
  const { box, rows, said, walk } = table();
  pointer(box, "pointerover", rows[1]);
  pointer(box, "pointerdown", rows[1]);
  pointer(box, "click", rows[1]);
  assert.deepEqual(said, [[1, "over"]], "the click reads nothing that the mouse has not");
  press(box, "ArrowDown");
  assert.deepEqual(said.at(-1), [2, "keys"]);
  const again = [new Fake(), new Fake()];
  walk.rows(again as unknown as HTMLElement[]);
  pointer(box, "pointerover", rows[1]);
  assert.deepEqual(said.length, 2, "a row of the table before is read no more");
  tap(box, again[1]);
  press(box, "ArrowUp");
  assert.deepEqual(said.slice(-2), [[1, "tap"], [0, "keys"]]);
});
