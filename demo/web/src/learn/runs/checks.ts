// `turbo run checks`: one analysis that finds the PII of a text, for the
// kinds of number whose check digits can be done by hand: card numbers
// (Luhn), IBANs (divided by 97) and the Spanish DNI (divided by 23). The
// sums are done on the page (viz/checkdigits.ts), to be shown step by
// step; what counts as a number is the server's answer.

import { el } from "../../dom.js";
import { AnalysisService, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { checksIn } from "../../viz/checkdigits.js";
import { checkReads, HEADINGS, markReads, NONE, row, story, tooMany, type Focus } from "../../viz/checkstory.js";
import { analyzed, typedOf } from "../analysis.js";
import { checkDial } from "../checkdial.js";
import { recipe } from "../contract.js";
import { howOf, narrated } from "../narrated.js";
import { findingsOf, piiRequest } from "../piidoc.js";
import { rowWalk } from "../rowwalk.js";
import { textOf } from "../viewdoc.js";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 4600;
const MOVE_MS = 3400;

/** The most numbers that the picture draws. */
export const MOST_NUMBERS = 3;

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a digit to turn its dial back to it.";

export const checks = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  // The step is a set of rules, so it needs no model.
  off: () => "",
  picks: (settings) => [{ kind: "lines", key: "text", label: "The text", values: settings.all("text"), whole: true }],
  request: (settings) => piiRequest(textOf(settings)),
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer, { text }) {
    // An answer about PII says where it is and does not repeat the text, so the text is the request's.
    const all = checksIn(text, findingsOf(typedOf(answer)));
    if (!all.length) return box.replaceChildren(el("p", { class: "turbo-note", text: NONE }));
    if (all.length > MOST_NUMBERS) throw new Error(tooMany(all.length, MOST_NUMBERS));
    box.replaceChildren(figure(text, all));
  },
});

let figures = 0;

/** The figure: the narration, the picture, the clock, the reading line, then the table. */
function figure(text: string, all: ReturnType<typeof checksIn>): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `cd-${++figures}`;
  const frames = story(all);
  const view = checkDial(text, all);

  const rowEls = all.map((c) => {
    const [number, ...rest] = row(c);
    return el("tr", {}, el("th", { scope: "row", text: number }), rest.map((cell) => el("td", { text: cell })));
  });
  const table = el("table", { class: "turbo-matrix vt-table cd-table", "aria-labelledby": `${id}-t` }, el("thead", {}, el("tr", {}, HEADINGS.map((h) => el("th", { scope: "col", text: h })))), el("tbody", {}, rowEls));
  const tableBox = el("div", { class: "turbo-scroll st-scroll", tabindex: "0", role: "group", "aria-label": "The numbers, one per row" }, table);

  const told = narrated<Focus>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "From the digits to the check",
      idle: IDLE,
      readings: all.flatMap((c) => [checkReads(c), ...c.marks.map((_, i) => markReads(c, i))]),
      reads: ({ num, mark }) => (mark === null ? checkReads(all[num]) : markReads(all[num], mark)),
      show: (frame, ms) => view.show(frames[frame], ms),
      light(focus) {
        view.light(focus);
        rowEls.forEach((tr, k) => tr.classList.toggle("lit", k === focus?.num));
      },
    },
    reduced,
  );
  view.onPoint((focus, by) => told.point(focus, howOf(by)));
  rowWalk(tableBox, rowEls, (i, by) => told.point(i === null ? null : { num: i, mark: null }, howOf(by)));

  return el(
    "div",
    { class: "cd-figure" },
    el("div", { class: "turbo-stage cd-stage" }, told.says, view.root, told.clock, told.line),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id: `${id}-t`, text: "Each number, its calculation, and what the server says." }), tableBox),
  );
}
