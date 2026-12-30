// A table is one Tab stop, its scroll box (docs/manual.md, "The rules
// every block keeps"). The rows lose their own Tab stops, and the arrow
// keys on the box walk them: ArrowDown and ArrowUp one row, Home and End
// the first and the last, Escape lets go. A row walked to does what a
// mouse over it or a tap on it does (the caller's `point`: its class, the
// mark it lights in the picture, the reading line) and scrolls into view.
//
// Walking scrolls the page under a resting pointer, and the browser
// reports that as if the pointer had moved. No reader pointed there, so
// the row walked to stays the one read (`rests` in learn/pointing.ts).
// Run scrolls to its answer in the same way: a row of the new table that
// comes under the mouse is not read until the mouse moves. In a table
// whose rows change places (`moved`), a mouse at rest goes on reading the
// row it was put on, wherever that is now.

import { lastPlace, onTap, resting, rests, stray } from "./pointing.js";

/** The table with a row walked to, if any. One at most: one box at a time has the focus. */
let walking: { box: HTMLElement; row: () => HTMLElement | undefined; again: () => void } | null = null;

/** The row the arrow keys have walked to, if any. */
export const walkedRow = (): HTMLElement | undefined => walking?.row();

if (typeof document !== "undefined") {
  // A picture that scrolls away from a resting pointer lets go of what was pointed at, and the row
  // goes dark with it. A listener added here runs after the picture's own and points at the row again.
  const scrolled = (e: PointerEvent): void => {
    const walk = walking;
    if (walk === null || !rests(e) || walk.box.contains(e.target as Node)) return;
    e.target?.addEventListener(e.type, walk.again, { once: true });
  };
  document.addEventListener("pointerenter", scrolled, true);
  document.addEventListener("pointerleave", scrolled, true);
}

/**
 * Where `key` takes the walk among `count` rows from row `at` (from 0,
 * or null when no row is walked to): one row on or back, never past
 * either end; the first row from none. `null` lets go; `undefined` is a
 * key the walk does not take, which goes on to the page.
 */
export function walkKey(count: number, at: number | null, key: string): number | null | undefined {
  if (key === "Escape") return at === null ? undefined : null;
  if (count <= 0) return undefined;
  switch (key) {
    case "ArrowDown":
      return at === null ? 0 : Math.min(count - 1, at + 1);
    case "ArrowUp":
      return at === null ? 0 : Math.max(0, at - 1);
    case "Home":
      return 0;
    case "End":
      return count - 1;
    default:
      return undefined;
  }
}

/** How the reader came to a row, or let go of one: a mouse over it, a finger's tap on it, or the arrow keys. */
export type By = "over" | "tap" | "keys";

export interface RowWalk {
  /** Hands the walk the rows of a table filled again; their Tab stops go, and the walk lets go. */
  rows(rows: HTMLElement[]): void;
  /** The same for rows that change places. The ones that come under the mouse are not pointed at until it moves. */
  moved(rows: HTMLElement[]): void;
  /** The row walked to, from 0, or null. */
  at(): number | null;
}

/**
 * Makes `box`, a table's scroll box (`tabindex="0"`, `role="group"`),
 * the table's one stop, and `rows` readable with the keys, a mouse or a
 * finger. `point(i, by)` reads row `i`, and null lets go: when a mouse
 * leaves, at Escape, or when the focus leaves a box whose rows were
 * walked. A tapped row stays until something else is read.
 */
export function rowWalk(box: HTMLElement, rows: HTMLElement[], point: (i: number | null, by: By) => void): RowWalk {
  let all: HTMLElement[] = [];
  let at: number | null = null;
  // The row last clicked or tapped, which the keys go on from, and the row the mouse is over.
  let from: number | null = null;
  let over: number | null | undefined = null;
  // Where the mouse was when the table was made or its rows changed places, until it moves from there.
  let put: ReturnType<typeof lastPlace>;
  const me = { box, row: () => (at === null ? undefined : all[at]), again: (): void => void (at !== null && point(at, "keys")) };
  const go = (i: number | null): void => {
    at = i;
    from = over = null;
    walking = i === null ? null : me;
    point(i, "keys");
    if (i !== null) all[i]?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  };
  const take = (next: HTMLElement[]): void => {
    all = next;
    at = from = over = null;
    put = undefined;
    for (const r of all) r.removeAttribute("tabindex");
  };
  take(rows);
  put = lastPlace();
  /** The row an event is in, or null between the rows and over the head. */
  const rowOf = (e: Event): number | null => {
    const i = all.findIndex((r) => r.contains(e.target as Node));
    return i < 0 ? null : i;
  };
  // The mouse: the row it is over. When it leaves, the row walked to is read again, if there is one.
  const hover = (e: PointerEvent, i: number | null): void => {
    if (stray(e) || (at !== null && rests(e)) || i === over) return;
    over = i;
    if (i === null && at !== null) point(at, "keys");
    else point(i, "over");
  };
  /** Whether the mouse has moved since the table was made or its rows changed places. */
  const free = (e: PointerEvent): boolean => {
    if (resting(put, e.clientX, e.clientY)) return false;
    put = undefined;
    return true;
  };
  box.addEventListener("pointerover", (e) => free(e) && hover(e, rowOf(e)));
  // Its first move may stay inside the row that came under it, which it then never enters.
  box.addEventListener("pointermove", (e) => put !== undefined && free(e) && hover(e, rowOf(e)));
  box.addEventListener("pointerleave", (e) => {
    free(e);
    hover(e, null);
  });
  onTap(box, (press) => {
    const i = rowOf(press);
    if (i !== null) point(i, "tap");
  });
  box.addEventListener("click", (e) => void (from = rowOf(e) ?? from));
  box.addEventListener("keydown", (e) => {
    // Alt+Left and its like are the browser's own.
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const next = walkKey(all.length, at ?? from, e.key);
    if (next === undefined) return;
    e.preventDefault();
    if (next !== null || at !== null) return go(next);
    from = null;
    point(null, "tap");
  });
  box.addEventListener("blur", () => {
    from = null;
    if (at !== null) go(null);
  });
  return {
    rows: take,
    moved(next) {
      take(next);
      // What the mouse was put on is still read, so leaving lets go of it.
      over = undefined;
      put = lastPlace();
    },
    at: () => at,
  };
}
