// `turbo run triples`: the same analysis as `run parse`, and from its
// trees one row for each verb with a subject and an object: who did
// what. The figure fills the rows from the text. The table has each row
// with the arcs its two phrases hang on.

import { el } from "../../dom.js";
import { AnalysisService, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import type { Parse } from "../../viz/deptree.js";
import { HEADINGS, cells, reads, story, triplesOf, type Triple } from "../../viz/triplestory.js";
import { analyzed, typedOf } from "../analysis.js";
import { recipe } from "../contract.js";
import { howOf, narrated } from "../narrated.js";
import { rowWalk } from "../rowwalk.js";
import { parserOff, parserPicks, parserRequest, treesOf } from "../treedoc.js";
import { tripleRows } from "../triplerows.js";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 4000;
const MOVE_MS = 1900;

/** The most rows the picture has, and the most words of the text over them. */
export const MOST_ROWS = 16;
export const MOST_WORDS = 250;

/** What the block says of a text that gives no row. */
export const NONE = "No verb here has both a subject and an object, so the table stays empty.";

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a row to see the arcs it was made from.";

export const triples = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  off: parserOff,
  picks: parserPicks,
  request: parserRequest,
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer) {
    const parses = treesOf(typedOf(answer));
    const size = parses.reduce((sum, { words }) => sum + words.length, 0);
    if (size > MOST_WORDS) throw new Error(`the text has ${size} words, and this block draws at most ${MOST_WORDS}`);
    const found = triplesOf(parses);
    if (found.length > MOST_ROWS) throw new Error(`the text has ${found.length} verbs with a subject and an object, and this block draws at most ${MOST_ROWS}`);
    box.replaceChildren(found.length ? figure(parses, found) : el("p", { class: "turbo-note", text: NONE }));
  },
});

let figures = 0;

/** The figure: the narration, the picture, the clock, the reading line, then the table. */
function figure(parses: readonly Parse[], found: readonly Triple[]): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `svo-${++figures}`;
  const frames = story(parses, found);
  const view = tripleRows(parses, found, "The text, and a table of who did what. Up and Down walk the rows.");

  const rowEls = found.map((t) => el("tr", {}, cells(parses, t).map((text, k) => (k === 0 ? el("td", { class: "num", text }) : k === 1 ? el("th", { scope: "row", text }) : el("td", { text })))));
  const table = el("table", { class: "turbo-matrix vt-table svo-numbers", "aria-labelledby": `${id}-t` }, el("thead", {}, el("tr", {}, HEADINGS.map((h) => el("th", { scope: "col", text: h })))), el("tbody", {}, rowEls));
  const tableBox = el("div", { class: "turbo-scroll st-scroll", tabindex: "0", role: "group", "aria-label": "Who did what, one per row" }, table);

  const told = narrated<number>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "From the text to the table",
      idle: IDLE,
      readings: found.map((t) => reads(parses, t)),
      reads: (row) => reads(parses, found[row]),
      show: (frame, ms) => view.show(frames[frame], ms),
      light(row) {
        view.light(row);
        rowEls.forEach((tr, k) => tr.classList.toggle("lit", k === row));
      },
    },
    reduced,
  );
  view.onPoint((row, by) => told.point(row, howOf(by)));
  rowWalk(tableBox, rowEls, (row, by) => told.point(row, howOf(by)));

  return el(
    "div",
    { class: "dp-figure" },
    el("div", { class: "turbo-stage dp-stage svo-stage" }, told.says, view.root, told.clock, told.line),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id: `${id}-t`, text: "Each verb with its subject and its object, and the arcs they hang on." }), tableBox),
  );
}
