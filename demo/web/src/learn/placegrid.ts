// The first hundred places of a search, ten to a row, with a mark where
// each of the sentences stands that the search should find. The first
// row is what the search answers with. The places that rescoring takes,
// the candidates, are shaded.

import { el } from "../dom.js";
import { s as svg } from "../viz/svg.js";
import { pointIn } from "./pointing.js";
import type { By } from "./rowwalk.js";

/** How many places there are, and how many are in a row. */
export const PLACES = 100;
const ROW = 10;
/** The size of a place, and the space between two, in the drawing's units. */
const CELL = 14;
const GAP = 2;
const PITCH = CELL + GAP;

export interface PlaceGrid {
  root: HTMLElement;
  /** Puts the wanted sentences at their places, from 1 on, in the order they were given; the first `taken` places are shaded. `ms` 0 moves nothing. */
  show(places: readonly number[], taken: number, ms: number): void;
  light(sentence: number | null): void;
  onPoint(tell: (sentence: number | null, by: By) => void): void;
}

/** The grid for `wanted` sentences, the nearest by float32 first, among `n`. */
export function placeGrid(wanted: readonly number[], n: number): PlaceGrid {
  const places = Math.min(PLACES, n);
  const rows = Math.ceil(places / ROW);
  const at = (place: number): { x: number; y: number } => ({ x: ((place - 1) % ROW) * PITCH, y: Math.floor((place - 1) / ROW) * PITCH });
  const cells = Array.from({ length: places }, (_, k) => svg("rect", { class: "rc-cell", ...at(k + 1), width: CELL, height: CELL, rx: 2.5 }));
  const marks = wanted.map((_, k) => svg("g", { class: "rc-chip" }, svg("rect", { width: CELL, height: CELL, rx: 2.5 }), svg("text", { x: CELL / 2, y: CELL / 2 + 3.4 }, String(k + 1))));
  const drawing = svg("svg", { class: "rc-places", viewBox: `-1 -1 ${ROW * PITCH - GAP + 2} ${rows * PITCH - GAP + 2}`, "aria-hidden": "true" }, ...cells, ...marks);
  const further = el("p", { class: "rc-further" });
  const root = el("div", { class: "rc-grid" }, el("p", { class: "rc-caption", text: `Places 1 to ${places}` }), drawing, further);
  let tell: (sentence: number | null, by: By) => void = () => {};
  /** The mark an event is on. */
  const markOf = (e: Event): number | null => {
    const k = marks.findIndex((m) => m.contains(e.target as Node));
    return k < 0 ? null : wanted[k];
  };
  pointIn(drawing, (e) => tell(markOf(e), "over"), () => tell(null, "over"), (e) => tell(markOf(e), "tap"));
  return {
    root,
    show(now, taken, ms) {
      cells.forEach((cell, k) => {
        cell.classList.toggle("in", k < taken);
        // The places that rescoring takes light up one after another.
        cell.style.transitionDelay = ms > 0 && k >= ROW ? `${Math.round(((k - ROW) / PLACES) * ms)}ms` : "";
      });
      drawing.style.setProperty("--ms", `${Math.round(ms)}ms`);
      let far = 0;
      marks.forEach((mark, k) => {
        const inside = now[k] <= places;
        if (!inside) far += 1;
        // A sentence that is further down leaves the grid at its foot.
        const p = at(inside ? now[k] : places);
        mark.style.transform = `translate(${p.x}px, ${inside ? p.y : p.y + PITCH}px)`;
        mark.classList.toggle("far", !inside);
      });
      further.textContent = far ? `${far} more after place ${places}` : "";
    },
    light(sentence) {
      marks.forEach((mark, k) => mark.classList.toggle("lit", wanted[k] === sentence));
    },
    onPoint(f) {
      tell = f;
    },
  };
}
