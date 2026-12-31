// The figure of `run catalog`: the shelves with a tile for each entry,
// the licences that put the reader's entry on its shelf, and the three
// states it can be in (viz/catalogstory.ts has the words).

import { el } from "../dom.js";
import { catalogStory, shelfReads, shelves, states, type CatalogDoc } from "../viz/catalogstory.js";
import { howOf, narrated } from "./narrated.js";
import { rowWalk } from "./rowwalk.js";

export function catalogView(doc: CatalogDoc): HTMLElement {
  const frames = catalogStory(doc);
  const kinds = shelves(doc);
  const rows = kinds.map((s) =>
    el("div", { class: "ct-shelf" }, el("span", { class: "ct-name" }, el("b", { text: s.name }), ` ${s.ids.length}`), el("span", { class: "ct-tiles", "aria-hidden": "true" }, s.ids.map((id) => el("i", { class: id === doc.id ? "ct-tile ct-mine" : "ct-tile", title: id })))),
  );
  const papers = [{ name: "the artifact itself", licence: doc.licence }, ...doc.sources];
  const licences = el("ul", { class: "ct-papers" }, papers.map((p) => el("li", {}, el("b", { text: p.licence }), ` ${p.name}`)));
  const steps = el("ol", { class: "ct-states" }, states(doc).map((s) => el("li", { class: s.yes ? "ct-yes" : "ct-no" }, el("b", { text: `${s.name}: ${s.yes ? "yes" : "no"}` }), el("small", { text: s.what }))));
  const box = el("div", { class: "ct-shelves", tabindex: "0", role: "group", "aria-label": "The shelves of the catalog, the friendliest first" }, rows);
  const told = narrated<number>(
    {
      frames,
      frameMs: 5200,
      moveMs: 600,
      label: "One entry of the catalog, step by step",
      idle: "Point at a shelf to read what its class asks of you.",
      readings: kinds.map((_, i) => shelfReads(doc, i)),
      reads: (i) => shelfReads(doc, i),
      show(k) {
        const { stage } = frames[k];
        box.classList.toggle("ct-found", stage !== "shelves");
        licences.classList.toggle("ct-later", stage === "shelves" || stage === "entry");
        steps.classList.toggle("ct-later", stage !== "states");
      },
      light(i) {
        rows.forEach((r, k) => r.classList.toggle("lit", k === i));
      },
    },
    matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  rowWalk(box, rows, (i, by) => told.point(i, howOf(by)));
  return el("div", { class: "rc-figure ct-figure" }, el("div", { class: "turbo-stage rk-stage" }, told.says, box, licences, steps, told.clock, told.line));
}
