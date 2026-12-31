// `turbo run normalize`: a text and the queries of a search through one
// chain of normalization steps, and which of the queries each view of
// the text has. The text is one call. Each query is a call of its own
// with the same steps, unless the reader leaves the queries as typed.
// The page looks for the bytes of the query in the bytes of the view.
// It plays view by view and ends on the text as sent, with every query
// that was found mapped back to it. Two tables hold every number.

import { el } from "../../dom.js";
import { AnalysisService, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { codePoint, glyphOf, labelled } from "../../viz/charnames.js";
import { queryIn, sameFocus, type Focus } from "../../viz/normplaces.js";
import { editReads, editRows, editsCaption, foundIn, hitCell, legible, normDoc, queriesCaption, queryReads, shortName, story, summaryLine, type NormDoc } from "../../viz/normstory.js";
import { analyzed } from "../analysis.js";
import { recipe, type Pick, type Settings } from "../contract.js";
import { normalizedOf, normRequest, stepsOf } from "../normdoc.js";
import { howOf, narrated } from "../narrated.js";
import { rowWalk } from "../rowwalk.js";
import { stepText } from "../steptext.js";
import { textOf, textPick, unescaped } from "../viewdoc.js";

/** How long a frame stays while the figure plays, and how long its move takes: the edits, the lines closing up, the finds. */
const FRAME_MS = 3900;
const MOVE_MS = 1800;

/** The longest text the picture draws, in characters, and the most queries a run sends. */
export const MOST_CHARS = 2000;
export const MOST_QUERIES = 20;

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a marked place or at a query to see which bytes it is.";

/** What a run was asked besides its text, by the request it made. */
const asked = new WeakMap<AnalyzePipelineRequest, { queries: string[]; same: boolean }>();
/** The answers for the queries, by the answer for the text. */
const alongside = new WeakMap<AnalyzeProgressiveEvent, AnalyzeProgressiveEvent[]>();

/** The queries a block's settings give, with their escapes read. */
export function queriesOf(settings: Settings): string[] {
  const queries = settings.all("query").map(unescaped);
  if (!queries.length) throw new Error("there is no query: write one or more in the box");
  if (queries.length > MOST_QUERIES) throw new Error(`there are ${queries.length} queries, and a run takes at most ${MOST_QUERIES}`);
  return queries;
}

/** Whether the queries go through the steps too: `normalize-query` is `yes` when a block does not give it. */
export function sameSteps(settings: Settings): boolean {
  const same = settings.one("normalize-query") ?? "yes";
  if (same !== "yes" && same !== "no") throw new Error(`normalize-query is ${same}, and it must be yes or no`);
  return same === "yes";
}

/** The reader's choice of what happens to the queries. The page starts a choice on its first option, so the lesson's own comes first. */
export function queryPick(settings: Settings): Pick {
  const options = [
    { value: "yes", label: "Normalize them too" },
    { value: "no", label: "Leave them as typed" },
  ];
  if (settings.one("normalize-query") === "no") options.reverse();
  return { kind: "choice", key: "normalize-query", label: "Queries", options };
}

/** The request for the text. What it does not carry, the queries, is kept beside it for the call. */
export function normalizeRequest(settings: Settings): AnalyzePipelineRequest {
  const text = textOf(settings);
  const size = [...text].length;
  if (size > MOST_CHARS) throw new Error(`the text has ${size} characters, and this block draws at most ${MOST_CHARS}`);
  const request = normRequest(text, stepsOf(settings));
  asked.set(request, { queries: queriesOf(settings), same: sameSteps(settings) });
  return request;
}

/** The figure's document: the text's views, and the queries through the same steps or as typed. */
export function docOf(request: AnalyzePipelineRequest, answer: AnalyzeProgressiveEvent, queries: readonly string[], answers: readonly AnalyzeProgressiveEvent[]): NormDoc {
  return normDoc(
    normalizedOf(answer, request.steps),
    queries.map((typed, i) => (answers[i] ? { typed, texts: normalizedOf(answers[i], request.steps).texts } : { typed })),
  );
}

export const normalize = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  // The normalization steps need no model.
  off: () => "",
  picks: (settings) => [
    textPick(settings),
    { kind: "lines", key: "query", label: "The queries, one per line", values: settings.all("query") },
    { kind: "lines", key: "step", label: "The steps, one per line, in the order they run", values: settings.all("step") },
    queryPick(settings),
  ],
  request: (settings) => normalizeRequest(settings),
  async call(request, ctx) {
    const { queries, same } = asked.get(request) ?? { queries: [], same: false };
    const [answer, ...answers] = await Promise.all([analyzed(request, ctx), ...(same ? queries.map((q) => analyzed(normRequest(q, request.steps), ctx)) : [])]);
    alongside.set(answer, answers);
    return answer;
  },
  calls(request) {
    const want = asked.get(request);
    return want?.same ? 1 + want.queries.length : 1;
  },
  draw(box, answer, request) {
    const doc = docOf(request, answer, asked.get(request)?.queries ?? [], alongside.get(answer) ?? []);
    const note = el("p", { class: "turbo-note turbo-where", text: summaryLine(doc) });
    box.replaceChildren(note, figure(doc));
  },
});

let figures = 0;

const span = (s: { start: number; end: number }): string => `${s.start}..${s.end}`;

/** The characters of an edit as a table cell shows them: each with its label or glyph and its code point. */
function chips(text: string): HTMLElement {
  if (text === "") return el("span", { class: "vt-nothing", text: "nothing" });
  return el(
    "span",
    { class: "vt-chips" },
    [...text].map((ch) => el("span", { class: "vt-chip" }, el("span", { class: labelled(ch) ? "g lab" : "g", text: glyphOf(ch) }), el("span", { class: "cp", text: codePoint(ch) }))),
  );
}

/** The figure: the narration, the stage, the clock, the legend, the reading line, then the tables. */
export function figure(doc: NormDoc): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const frames = story(doc);
  const edits = editRows(doc);
  const stage = stepText(doc, frames, !reduced);
  const last = doc.views.length - 1;
  // Everything the reading line can say, but for the digits of a place: an edit as sent, just before its step, just after it and at the end, and the first and the last place of each query in each frame.
  const readings = [
    ...edits.flatMap((e) => [0, e.view - 1, e.view, last].map((view) => editReads(doc, e, view))),
    ...frames.flatMap((f) => doc.queries.flatMap((_, i) => [queryReads(doc, i, f), queryReads(doc, i, f, queryIn(doc, i, f).length - 1)])),
  ];

  // The queries: one row each, one column for each view, and the place in the text as sent.
  const id = `nz-t-${++figures}`;
  const queryEls = doc.queries.map((q) =>
    el("tr", {}, el("th", { scope: "row", text: legible(q.typed) }), q.hits.map((h) => el("td", { class: "num", text: hitCell(h) })), el("td", { class: "num", text: hitCell(q.sent) })),
  );
  const queryTable = el(
    "table",
    { class: "turbo-matrix vt-table nz-table", "aria-labelledby": `${id}-queries` },
    el("thead", {}, el("tr", {}, ["query", ...doc.views.map((v) => shortName(v.step)), "mapped back"].map((h) => el("th", { scope: "col", text: h })))),
    el("tbody", {}, queryEls),
    el(
      "tfoot",
      {},
      el("tr", {}, el("th", { scope: "row", text: "found" }), doc.views.map((_, k) => el("td", { class: "num", text: `${foundIn(doc, k).length} of ${doc.queries.length}` })), el("td", {})),
      el("tr", {}, el("th", { scope: "row", text: "bytes of text" }), doc.views.map((v) => el("td", { class: "num", text: String(v.bytes) })), el("td", { class: "num", text: String(doc.views[0].bytes) })),
    ),
  );
  const editEls = edits.map((e) =>
    el("tr", {}, el("th", { scope: "row", text: e.name }), el("td", { class: "num", text: span(e.before) }), el("td", {}, chips(e.was)), el("td", { class: "num", text: span(e.after) }), el("td", {}, chips(e.became))),
  );
  const editTable = el(
    "table",
    { class: "turbo-matrix vt-table nz-table", "aria-labelledby": `${id}-edits` },
    el("thead", {}, el("tr", {}, ["step", "place before", "was", "place after", "became"].map((h) => el("th", { scope: "col", text: h })))),
    el("tbody", {}, editEls),
  );
  const queriesBox = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The queries, one per row" }, queryTable);
  const editsBox = edits.length ? el("div", { class: "turbo-scroll vl-scroll", tabindex: "0", role: "group", "aria-label": "The edits, one per row" }, editTable) : null;

  const told = narrated<Focus>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "Normalizing the text",
      idle: IDLE,
      readings,
      reads: (focus, frame) => ("query" in focus ? queryReads(doc, focus.query, frames[frame], focus.hit) : editReads(doc, edits[focus.edit], frames[frame].view)),
      show: stage.show,
      light(focus, frame) {
        stage.light(focus);
        const f = frames[frame];
        queryEls.forEach((tr, i) => {
          tr.classList.toggle("lit", sameFocus(focus, { query: i }));
          // The column of the view that is drawn, and on the last frame the one of the text as sent.
          const column = f.back ? last + 2 : f.view + 1;
          [...tr.children].forEach((td, k) => td.classList.toggle("nz-now", k === column && queryIn(doc, i, f).length > 0));
        });
        editEls.forEach((tr, i) => tr.classList.toggle("lit", sameFocus(focus, { edit: i })));
      },
    },
    reduced,
  );
  stage.onPoint(told.point);
  stage.onStop(told.seek);
  rowWalk(queriesBox, queryEls, (i, by) => told.point(i === null ? null : { query: i }, howOf(by)));
  if (editsBox) rowWalk(editsBox, editEls, (i, by) => told.point(i === null ? null : { edit: i }, howOf(by)));

  const legend = el(
    "p",
    { class: "turbo-legend nz-legend" },
    el("span", {}, el("i", { class: "nz-key nz-key-hit" }), "a query that is found"),
    el("span", {}, el("i", { class: "nz-key nz-key-edit" }), "a place that a step changes"),
    el("span", {}, el("span", { class: "nz-key nz-key-label" }, el("b", { text: "SHY" })), "a hidden character"),
  );
  const tables = el(
    "div",
    { class: "vt-tables" },
    el("p", { class: "vt-caption", id: `${id}-queries`, text: queriesCaption(doc) }),
    queriesBox,
    el("p", { class: "vt-caption", id: `${id}-edits`, text: editsCaption(doc) }),
    editsBox,
  );
  return el("div", { class: "nz-figure" }, el("div", { class: "turbo-stage nz-box" }, told.says, stage.root, told.clock, legend, told.line), tables);
}
