// The figure of `run entities` with `method: all`: the text once for each
// way of finding names, one under the other, with what that way found
// marked in it (viz/threeways.ts has the arithmetic and the words).

import { el } from "../dom.js";
import { rowsOf, waysReads, waysStory, waysTable, type WaysDoc } from "../viz/threeways.js";
import { howOf, narrated } from "./narrated.js";
import { rowWalk } from "./rowwalk.js";

let figures = 0;

export function waysFigure(doc: WaysDoc): HTMLElement {
  const frames = waysStory(doc);
  const rows = rowsOf(doc);
  const id = `wy-${++figures}`;
  const marks: { row: number; mark: HTMLElement }[] = [];
  const lanes = doc.ways.map((way, w) => {
    const text = el("p", { class: "wy-text" });
    let at = 0;
    rows.forEach((row, i) => {
      const f = row.by[w];
      // A mark inside another one has its row in the table alone.
      if (!f || f.start < at) return;
      const mark = el("mark", { style: `--hue: var(--hue-${i % 6})` }, doc.text.slice(f.start, f.end), el("small", { text: f.kind }));
      marks.push({ row: i, mark });
      text.append(doc.text.slice(at, f.start), mark);
      at = f.end;
    });
    text.append(doc.text.slice(at));
    return el("div", { class: "wy-lane" }, el("span", { class: "wy-name", text: way.name + (way.found ? "" : ", no model loaded") }), text);
  });
  const cells = waysTable(doc);
  const lines = cells.map((c) => el("tr", {}, c.map((text, k) => (k ? el("td", { class: text === "missed" || text === "no model" ? "wy-none" : undefined, "data-head": doc.ways[k - 1].name, text }) : el("th", { scope: "row", text })))));
  const heads = ["in the text", ...doc.ways.map((w) => w.name)];
  const table = el("table", { class: "turbo-matrix vt-table rk-table rk-cards", "aria-labelledby": id }, el("thead", {}, el("tr", {}, heads.map((text) => el("th", { scope: "col", text })))), el("tbody", {}, lines));
  const box = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "What each way made of each name" }, table);
  const told = narrated<number>(
    {
      frames,
      frameMs: 4600,
      moveMs: 700,
      label: "The ways of finding names, one after another",
      idle: doc.ways.length > 1 ? "Point at a mark or a row of the table to compare the ways." : "Point at a mark or a row of the table to find one in the other.",
      readings: rows.map((_, i) => waysReads(doc, i)),
      reads: (i) => waysReads(doc, i),
      show(frame) {
        lanes.forEach((lane, w) => {
          lane.classList.toggle("wy-later", w > frame);
          lane.classList.toggle("wy-now", w === frame);
        });
      },
      light(i) {
        for (const { row, mark } of marks) mark.classList.toggle("lit", row === i);
        lines.forEach((tr, k) => tr.classList.toggle("lit", k === i));
      },
    },
    matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  for (const { row, mark } of marks) {
    mark.addEventListener("pointerenter", (e) => e.pointerType !== "touch" && told.point(row, "hover"));
    mark.addEventListener("pointerleave", (e) => e.pointerType !== "touch" && told.point(null, "hover"));
    mark.addEventListener("click", () => told.point(row, "pick"));
  }
  rowWalk(box, lines, (i, by) => told.point(i, howOf(by)));
  return el("div", { class: "rc-figure wy-figure" }, el("div", { class: "turbo-stage rk-stage" }, told.says, lanes, frames.length > 1 ? told.clock : null, told.line), el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id, text: "What each way made of each name" }), box));
}
