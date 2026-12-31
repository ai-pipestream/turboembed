// How a reader reads the parts of a picture: with the mouse over one,
// with a finger's tap on one, or with the keys, for which the whole
// picture is one stop of the Tab key (docs/manual.md, "The rules every
// block keeps"). A table has learn/rowwalk.ts for the same.

import { pointIn } from "./pointing.js";
import type { By } from "./rowwalk.js";

/**
 * Makes the parts of `root` readable. `under` gives the part that an
 * event is on, or null. `step` gives where a key takes the reader from a
 * part, or from none (null): null lets go, and undefined is a key that
 * does nothing here and is the page's own. `read` gets the part and how
 * the reader came to it.
 *
 * The keys go on from the part last clicked or tapped. One that was
 * tapped stays read when the focus leaves, one the keys walked to does
 * not.
 */
export function pictureWalk<T>(root: HTMLElement, under: (e: Event) => T | null, step: (from: T | null, key: string) => T | null | undefined, read: (at: T | null, by: By) => void): void {
  let walked: T | null = null;
  let clicked: T | null = null;
  pointIn(root, (e) => read(under(e), "over"), () => read(null, "over"), (e) => {
    walked = null;
    read(under(e), "tap");
  });
  root.addEventListener("click", (e) => void (clicked = under(e)));
  root.addEventListener("keydown", (e) => {
    // With one of these held a key is the browser's own.
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const to = step(clicked ?? walked, e.key);
    if (to === undefined) return;
    e.preventDefault();
    walked = to;
    clicked = null;
    read(to, "keys");
  });
  root.addEventListener("blur", () => {
    clicked = null;
    if (walked === null) return;
    walked = null;
    read(null, "keys");
  });
}
