// `turbo run pairs`: pairs of words through one chain of normalization
// steps, and the step that makes the two of each pair the same bytes.
// All the words go in one call, a vertical bar between them, so the
// request on the page shows every word once. It plays step by step, and
// a table has the length of every word in every view.

import { el } from "../../dom.js";
import { AnalysisService, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { APART, equalIn, pairCell, pairDoc, pairReads, PAIRS_CAPTION, pairsLine, pairStory, type PairDoc } from "../../viz/pairstory.js";
import { analyzed } from "../analysis.js";
import { recipe, type Settings } from "../contract.js";
import { howOf, narrated } from "../narrated.js";
import { normalizedOf, normRequest, stepsOf } from "../normdoc.js";
import { pairRows } from "../pairrows.js";
import { rowWalk } from "../rowwalk.js";
import { unescaped } from "../viewdoc.js";

/** How long a frame stays while the figure plays, and how long its move takes: the words turn over, then the equal ones join. */
const FRAME_MS = 3600;
const MOVE_MS = 1500;

/** The most pairs a run sends, and the longest word in characters. */
export const MOST_PAIRS = 20;
export const MOST_CHARS = 40;

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a pair to read where its two words differ.";

/** The words of a block's `pair` lines, two for each: `Straße | STRASSE`. */
export function wordsOf(settings: Settings): string[] {
  const lines = settings.all("pair");
  if (!lines.length) throw new Error("there is no pair: write one or more in the box, two words with a | between them");
  if (lines.length > MOST_PAIRS) throw new Error(`there are ${lines.length} pairs, and a run takes at most ${MOST_PAIRS}`);
  return lines.flatMap((line) => {
    const words = line.split("|").map((w) => unescaped(w.trim()));
    if (words.length !== 2 || words.some((w) => w === "")) throw new Error(`"${line}" is not a pair: write two words with one | between them`);
    for (const w of words) {
      // U+FF5C, the fullwidth bar, becomes an ordinary one under nfkc.
      if (/[|\uff5c]/u.test(w)) throw new Error(`"${line}" has a bar in one of its words, and a bar is what stands between two words`);
      if (/[\n\r]/.test(w)) throw new Error(`"${line}" has a line break in it, and a word must stay on one line`);
      if ([...w].length > MOST_CHARS) throw new Error(`"${w}" has ${[...w].length} characters, and this block draws at most ${MOST_CHARS}`);
    }
    return words;
  });
}

export const pairs = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  // The normalization steps need no model.
  off: () => "",
  picks: (settings) => [
    { kind: "lines", key: "pair", label: "The pairs, one per line, with a | between the two", values: settings.all("pair") },
    { kind: "lines", key: "step", label: "The steps, one per line, in the order they run", values: settings.all("step") },
  ],
  request: (settings) => normRequest(wordsOf(settings).join(APART), stepsOf(settings)),
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer, request) {
    const doc = pairDoc(normalizedOf(answer, request.steps));
    box.replaceChildren(el("p", { class: "turbo-note turbo-where", text: pairsLine(doc) }), figure(doc));
  },
});

let figures = 0;

/** The figure: the narration, the rows of pairs, the clock, the reading line, then the table. */
function figure(doc: PairDoc): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const frames = pairStory(doc);
  const rows = pairRows(doc, frames);
  const last = doc.names.length - 1;

  const id = `np-t-${++figures}`;
  const rowEls = doc.pairs.map((p) =>
    el(
      "tr",
      {},
      el("th", { scope: "row", text: p.a.texts[0] }),
      el("td", { class: "np-other", text: p.b.texts[0] }),
      doc.names.map((_, k) => el("td", { class: "num", text: pairCell(p, k) })),
      el("td", { text: p.equalAt < 0 ? "never" : doc.names[p.equalAt] }),
    ),
  );
  const table = el(
    "table",
    { class: "turbo-matrix vt-table nz-table", "aria-labelledby": id },
    el("thead", {}, el("tr", {}, ["left", "right", ...doc.names, "equal since"].map((h) => el("th", { scope: "col", text: h })))),
    el("tbody", {}, rowEls),
    el("tfoot", {}, el("tr", {}, el("th", { scope: "row", text: "equal" }), el("td", {}), doc.names.map((_, k) => el("td", { class: "num", text: `${equalIn(doc, k).length} of ${doc.pairs.length}` })), el("td", {}))),
  );
  const tableBox = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The pairs, one per row" }, table);

  const told = narrated<number>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "Normalizing the pairs",
      idle: IDLE,
      readings: frames.flatMap((f) => doc.pairs.map((_, i) => pairReads(doc, i, f.view))),
      reads: (pair, frame) => pairReads(doc, pair, frames[frame].view),
      show: rows.show,
      light(pair, frame) {
        rows.light(pair);
        rowEls.forEach((tr, i) => {
          tr.classList.toggle("lit", i === pair);
          const equal = doc.pairs[i].equalAt >= 0 && doc.pairs[i].equalAt <= frames[frame].view;
          [...tr.children].forEach((td, k) => td.classList.toggle("nz-now", equal && k === frames[frame].view + 2 && k <= last + 2));
        });
      },
    },
    reduced,
  );
  rows.onPoint(told.point);
  rows.onStop(told.seek);
  rowWalk(tableBox, rowEls, (i, by) => told.point(i, howOf(by)));

  return el(
    "div",
    { class: "nz-figure" },
    el("div", { class: "turbo-stage nz-box" }, told.says, rows.root, told.clock, told.line),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id, text: PAIRS_CAPTION }), tableBox),
  );
}
