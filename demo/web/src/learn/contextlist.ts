// The list of `run context`: the passages of a page in the order of a
// ranking, each with its place, its text and its cosine as a number and
// a bar. A passage's context stands over it once the story has it, and
// the names of a row's columns are among its own words. The rows go from
// one order to the next as those of any ranked list do (learn/listmoves.ts),
// and a mouse at rest goes on reading the passage it was put on.

import { el } from "../dom.js";
import { JOIN, partsOf, type Passage } from "../viz/context.js";
import { f3, type ContextFrame, type Row } from "../viz/contextstory.js";
import { EASING, listMoves } from "./listmoves.js";
import { rowWalk, type By } from "./rowwalk.js";

export interface ContextList {
  root: HTMLElement;
  /** Shows a frame; the move into it takes `ms`. */
  show(frame: ContextFrame, ms: number): void;
  /** Lights the row of a passage, or none. */
  light(passage: number | null): void;
  /** Called with the passage of the row the reader points at or walks to, or null. */
  onPoint(tell: (passage: number | null, by: By) => void): void;
}

/** How long a row's bar is: a cosine of 1 fills it, and one below 0 has none. */
const barOf = (cosine: number): string => `${(100 * Math.min(1, Math.max(0, cosine))).toFixed(1)}%`;

/** A list of the `passages` with room for `rows`. `followed` is the one the story follows, or -1. */
export function contextList(passages: readonly Passage[], rows: number, followed: number, label: string): ContextList {
  const body = el("tbody", {});
  const table = el("table", {}, el("thead", {}, el("tr", {}, el("th", { scope: "col", class: "cx-place", text: "#" }), el("th", { scope: "col", text: "passage" }), el("th", { scope: "col", class: "cx-score", text: "cosine" }))), body);
  const root = el("div", { class: "cx-list", tabindex: "0", role: "group", "aria-label": label, style: `--rows: ${rows}` }, table);
  let tell: (passage: number | null, by: By) => void = () => {};
  let shown: { row: Exclude<Row, "gap">; tr: HTMLElement; bar: HTMLElement }[] = [];
  let before = false;
  const put = listMoves(root, table, body);
  const walk = rowWalk(root, [], (i, by) => tell(i === null ? null : shown[i].row.passage, by));

  const rowOf = (row: Row, context: boolean): HTMLElement => {
    if (row === "gap") return el("tr", { class: "cx-gap" }, el("td", { class: "cx-place", text: "\u22ee" }), el("td", {}), el("td", {}));
    const passage = passages[row.passage];
    const bar = el("i", { style: `width: ${barOf(row.cosine)}` });
    // Each part of the context can get shorter than its words, and what separates the parts stays.
    const around = el("span", { class: "cx-around" }, context ? el("span", {}, passage.around.map((a) => el("span", {}, el("span", { text: a }), JOIN))) : "");
    const own = context ? partsOf(passage).map((p) => el("span", { class: p.context ? "cx-name" : undefined, text: p.text })) : [el("span", { text: passage.alone })];
    const tr = el(
      "tr",
      { class: row.passage === followed ? "cx-followed" : undefined },
      el("td", { class: "cx-place", text: String(row.place) }),
      el("td", { class: "cx-text" }, around, el("span", { class: "cx-own" }, own)),
      el("td", { class: "cx-score" }, el("span", { text: f3(row.cosine) }), el("span", { class: "cx-bar", "aria-hidden": "true" }, bar)),
    );
    shown.push({ row, tr, bar });
    return tr;
  };

  return {
    root,
    show(frame, ms) {
      const widths = new Map(shown.map((s) => [s.row.passage, s.bar.style.width]));
      const had = before;
      before = frame.context;
      shown = [];
      root.classList.toggle("bare", !frame.context);
      // The scores of a frame between the two rankings are still those of the first.
      root.classList.toggle("old", frame.context && !frame.scored);
      put(frame.rows.map((row) => ({ key: row === "gap" ? row : row.passage, tr: rowOf(row, frame.context) })), ms);
      walk.moved(shown.map((s) => s.tr));
      if (!(ms > 0)) return;
      for (const { row, tr, bar } of shown) {
        const width = widths.get(row.passage);
        if (width !== undefined && width !== bar.style.width) bar.animate([{ width }, { width: bar.style.width }], { duration: ms, easing: EASING });
        if (!frame.context || had) continue;
        // The context comes in from the left, one row after another, and its passage makes room for it.
        const timing = { duration: ms * 0.6, easing: EASING, delay: Math.min(row.place, rows) * 60, fill: "backwards" as const };
        tr.querySelector(".cx-around > span")?.animate([{ opacity: 0, transform: "translateX(-2.5rem)" }, { opacity: 1, transform: "none" }], timing);
        tr.querySelector(".cx-own")?.animate([{ transform: "translateY(calc(var(--around) / -2))" }, { transform: "none" }], timing);
      }
    },
    light(passage) {
      for (const { row, tr } of shown) tr.classList.toggle("lit", row.passage === passage);
    },
    onPoint(f) {
      tell = f;
    },
  };
}
