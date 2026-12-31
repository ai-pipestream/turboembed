// The figure of `run clients`: the bytes of a reply as one ribbon, cut
// into a row for each text, and the four bytes that make the first
// number (viz/bytestory.ts has the arithmetic).

import { el } from "../dom.js";
import { backwards, byteReads, byteRows, byteStory, firstBytes, numberAt, rowReads, shown, type BytesDoc } from "../viz/bytestory.js";
import { howOf, narrated } from "./narrated.js";
import { pictureWalk } from "./picturewalk.js";
import { rowWalk } from "./rowwalk.js";
import type { Sentence } from "../viz/sentence.js";

let figures = 0;

export function byteView(doc: BytesDoc): HTMLElement {
  const frames = byteStory(doc);
  const id = `by-${++figures}`;
  const texts = doc.texts.map((text, i) => el("li", { "data-part": String(i), style: `--hue: var(--hue-${i % 6})`, text }));
  const parts = doc.texts.map((_, i) => el("i", { "data-part": String(i), style: `--hue: var(--hue-${i % 6})` }, el("span", { text: `row ${i + 1}` })));
  const ribbon = el("div", { class: "by-ribbon", "aria-hidden": "true" }, parts);
  const cells = firstBytes(doc, 0).map((b, i) => el("b", { "data-part": String(doc.texts.length + i), style: `--at: ${i}`, text: b }));
  const value = el("output", { class: "by-value" });
  const four = el("div", { class: "by-four", "aria-hidden": "true" }, el("span", { class: "by-cells" }, cells), el("span", { text: " = " }), value);
  const root = el("div", { class: "by-picture", tabindex: "0", role: "group", "aria-label": "The rows of the reply and the four bytes of its first number" }, el("ol", { class: "by-texts" }, texts), ribbon, four);
  const heads = ["text", "bytes", "first number", "last number"];
  const lines = byteRows(doc).map((c) => el("tr", {}, c.map((text, k) => (k ? el("td", { class: "num", "data-head": heads[k], text }) : el("th", { scope: "row", text })))));
  const table = el("table", { class: "turbo-matrix vt-table rk-table rk-cards", "aria-labelledby": id }, el("thead", {}, el("tr", {}, heads.map((text) => el("th", { scope: "col", text })))), el("tbody", {}, lines));
  const box = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The row of each text" }, table);
  // The rows come first and then the four bytes.
  const reads = (i: number): Sentence => (i < texts.length ? rowReads(doc, i) : byteReads(doc, i - texts.length));
  const last = texts.length + cells.length - 1;
  const told = narrated<number>(
    {
      frames,
      frameMs: 5600,
      moveMs: 900,
      label: "From the bytes of the reply to its first number",
      idle: "Point at a row to find its bytes, or at one of the four bytes to see what it's worth.",
      readings: [...texts, ...cells].map((_, i) => reads(i)),
      reads,
      show(k) {
        const { stage } = frames[k];
        ribbon.dataset.stage = stage;
        four.dataset.stage = stage;
        value.textContent = shown(stage === "wrong" ? backwards(doc, 0) : numberAt(doc, 0, 0));
      },
      light(i) {
        for (const list of [texts, parts, lines]) list.forEach((e, k) => e.classList.toggle("lit", k === i));
        cells.forEach((e, k) => e.classList.toggle("lit", texts.length + k === i));
      },
    },
    matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  const under = (e: Event): number | null => {
    const part = (e.target as Element | null)?.closest?.("[data-part]");
    return part ? Number(part.getAttribute("data-part")) : null;
  };
  pictureWalk<number>(root, under, (from, key) => {
    if (key === "Escape") return from === null ? undefined : null;
    const go: Record<string, number> = { ArrowRight: from === null ? 0 : Math.min(last, from + 1), ArrowLeft: from === null ? 0 : Math.max(0, from - 1), Home: 0, End: last };
    return go[key];
  }, (i, by) => told.point(i, howOf(by)));
  rowWalk(box, lines, (i, by) => told.point(i, howOf(by)));
  return el(
    "div",
    { class: "rc-figure by-figure" },
    el("div", { class: "turbo-stage rk-stage" }, told.says, root, told.clock, told.line),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id, text: "The row of each text" }), box),
  );
}
