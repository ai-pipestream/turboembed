// The figure of `run relations`: the names of the text one under another
// and the arrows beside them. Equal names slide into one row
// (viz/relationstory.ts has the frames).

import { el } from "../dom.js";
import { s as svg } from "../viz/svg.js";
import { arrowReads, arrowRows, homes, relationStory, type LadderFrame, type RelationDoc } from "../viz/relationstory.js";
import { howOf, narrated } from "./narrated.js";
import { rowWalk } from "./rowwalk.js";

const ROW = 44;
let figures = 0;

export function arrowLadder(doc: RelationDoc): HTMLElement {
  const frames = relationStory(doc);
  const home = homes(doc);
  const id = `al-${++figures}`;
  const names = doc.mentions.map((m, i) => el("div", { class: "al-name" }, el("span", { class: "al-number", text: `[${i}]` }), " ", el("b", { text: m.text }), " ", el("small", { text: m.kind })));
  const drawn = svg("svg", { class: "al-arrows", "aria-hidden": "true" });
  const root = el("div", { class: "al-ladder", role: "group", "aria-label": "The names in the order of the text, with the arrows between them" }, names, drawn);
  let frame: LadderFrame = frames[0];
  let lit: number | null = null;

  /** The row of each mention in this frame. */
  const rowsNow = (): number[] => {
    const own = doc.mentions.flatMap((_, i) => (!frame.joined || home[i] === i ? [i] : []));
    return doc.mentions.map((_, i) => own.indexOf(frame.joined ? home[i] : i));
  };
  const draw = (): void => {
    const rows = rowsNow();
    root.style.height = `${doc.mentions.length * ROW}px`;
    names.forEach((n, i) => {
      n.style.top = `${rows[i] * ROW}px`;
      n.classList.toggle("al-merged", frame.joined && home[i] !== i);
    });
    const wide = root.clientWidth;
    const from = Math.max(0, ...names.map((n) => n.offsetWidth)) + 10;
    const room = Math.max(60, wide - from - 8);
    const shown = doc.arrows.slice(0, frame.arrows);
    drawn.setAttribute("width", String(wide));
    drawn.setAttribute("height", String(doc.mentions.length * ROW));
    drawn.replaceChildren(
      ...shown.flatMap((a, k) => {
        const [y1, y2] = [a.subject, a.object].map((i, end) => rows[i] * ROW + ROW / 2 + (end ? 5 : -5) * Math.sign(rows[a.subject] - rows[a.object] || 1) * -1);
        // Arrows get their own depth, so that two of them never lie on one another.
        const depth = Math.min(room - 4, 34 + ((k % 4) * room) / 9);
        const x = from + depth;
        const on = lit === null ? (frame.walk.length ? frame.walk.includes(k) : frame.now === null || frame.now === k) : lit === k;
        const cls = `al-arrow${on ? " on" : ""}`;
        const line = svg("path", { class: cls, d: `M${from},${y1} C${x},${y1} ${x},${y2} ${from + 9},${y2}` });
        const head = svg("path", { class: `${cls} al-head`, d: `M${from},${y2} l10,-5 v10 z` });
        const label = svg("text", { class: cls, x: String(from + depth * 0.75 + 8), y: String((y1 + y2) / 2 + 4) }, a.kind);
        return [line, head, label];
      }),
    );
  };
  new ResizeObserver(draw).observe(root);

  const heads = ["from", "label", "to", "score"];
  const cells = arrowRows(doc);
  const lines = cells.map((c) => el("tr", {}, c.map((text, k) => (k ? el("td", { class: k === 3 ? "num" : undefined, "data-head": heads[k], text }) : el("th", { scope: "row", text })))));
  const table = el("table", { class: "turbo-matrix vt-table rk-table rk-cards", "aria-labelledby": id }, el("thead", {}, el("tr", {}, heads.map((text) => el("th", { scope: "col", text })))), el("tbody", {}, lines));
  const box = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "Every arrow with its score" }, table);
  const told = narrated<number>(
    {
      frames,
      frameMs: 5000,
      moveMs: 900,
      label: "The names, then the arrows one by one",
      idle: "Point at a row of the table to find its arrow.",
      readings: doc.arrows.map((_, i) => arrowReads(doc, i)),
      reads: (i) => arrowReads(doc, i),
      show(k) {
        frame = frames[k];
        draw();
      },
      light(i) {
        lit = i;
        lines.forEach((tr, k) => tr.classList.toggle("lit", k === i));
        draw();
      },
    },
    matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  rowWalk(box, lines, (i, by) => told.point(i, howOf(by)));
  return el(
    "div",
    { class: "rc-figure relations-result" },
    el("div", { class: "turbo-stage rk-stage" }, told.says, root, told.clock, told.line),
    doc.arrows.length ? el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id, text: "Every arrow with its score" }), box) : null,
  );
}
