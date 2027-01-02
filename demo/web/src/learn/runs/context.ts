// `turbo run context`: the passages of the page whose graph the block
// before this one kept, ranked against a question twice: each passage
// embedded by itself, and with its context in front, which is what the
// tree of blocks has around it. `InspectDocumentWindow` reads the text
// and the blocks out of the graph, with no new analysis, and
// `ModelInfer` gives the vectors.

import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService, DocumentWindowRequestSchema, type DocumentWindowRequest, type DocumentWindowResponse } from "../../gen/turbo_analysis_pb.js";
import { OffsetMode } from "../../gen/turbo_typed_annotations_pb.js";
import { cosine } from "../../vectors.js";
import { inContext, passagesOf, pageOfStretches, ranked, type Stretch } from "../../viz/context.js";
import { climber, contextNote, contextRows, contextStory, NOTHING, passageReads, ROWS, tableSays, type ContextDoc } from "../../viz/contextstory.js";
import { embedded, modelOff, modelPick, models } from "../book.js";
import { recipe, type Context, type Settings } from "../contract.js";
import { where } from "../devices.js";
import { contextList } from "../contextlist.js";
import { howOf, narrated } from "../narrated.js";
import { rowWalk } from "../rowwalk.js";
import { followCalls, graphName, keptGraph, staleWhenKept } from "./roundtrip.js";
import { modelIn } from "../modelpick.js";

/** The layer that has the blocks. */
const LAYER = "turbo:structure";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 4600;
const MOVE_MS = 1500;

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a passage to see the text that is sent to the model for it.";

/** What a run was asked besides the graph it reads. */
interface Asked {
  model: string;
  query: string;
  graph: string;
}

const asked = new WeakMap<DocumentWindowRequest, Asked>();
const came = new WeakMap<DocumentWindowResponse, ContextDoc>();

/** What a run found out besides the answer it is keyed by. */
export const docOf = (answer: DocumentWindowResponse): ContextDoc | undefined => came.get(answer);

/** The stretches of one window, in the unit of its offsets. */
export const stretchesOf = (answer: DocumentWindowResponse): Stretch[] => answer.segments.map((s) => ({ start: s.start, end: s.end, around: s.annotations.map((a) => ({ label: a.label, item: a.item })) }));

/** The rest of the windows of the page after the first answer, and what they all have. */
async function wholePage(request: DocumentWindowRequest, first: DocumentWindowResponse, ctx: Context): Promise<{ text: string; stretches: Stretch[] }> {
  const all = [first];
  for (let page = 1; page < (first.window?.pageCount ?? 1); page++) all.push(await ctx.clients.analysis.inspectDocumentWindow({ ...request, page }, { signal: ctx.signal }));
  return { text: all.map((w) => w.window?.text ?? "").join(""), stretches: all.flatMap(stretchesOf) };
}

export const context = recipe<DocumentWindowRequest, DocumentWindowResponse>({
  method: AnalysisService.method.inspectDocumentWindow,
  off: modelOff,
  picks(settings, ctx) {
    followCalls(graphName(settings));
    return [...modelPick(settings, ctx), { kind: "line", key: "query", label: "The question", value: settings.one("query") ?? "" }];
  },
  request(settings, ctx) {
    const query = (settings.one("query") ?? "").trim();
    if (!query) throw new Error("there is no question: write one in the box");
    const request = create(DocumentWindowRequestSchema, { graph: keptGraph(settings, ctx), view: 0, offsets: OffsetMode.UTF8, filterLayers: [LAYER] });
    asked.set(request, { model: modelIn(settings, models(ctx)), query, graph: graphName(settings) });
    return request;
  },
  async call(request, ctx) {
    const want = asked.get(request);
    if (!want) throw new Error("the request is not one this block made");
    const answer = await ctx.clients.analysis.inspectDocumentWindow(request, { signal: ctx.signal });
    const { text, stretches } = await wholePage(request, answer, ctx);
    const passages = passagesOf(pageOfStretches(text, stretches));
    // A page with nothing to search needs no vectors.
    const texts = passages.length ? [want.query, ...passages.map((p) => p.alone), ...passages.map(inContext)] : [];
    const vectors = texts.length ? await embedded(want.model, texts, ctx) : [];
    const bad = vectors.findIndex((v) => !v.every(Number.isFinite) || v.every((x) => x === 0));
    if (bad >= 0) {
      const where = bad === 0 ? "the question" : `passage ${((bad - 1) % passages.length) + 1} ${bad > passages.length ? "in context" : "by itself"}`;
      throw new Error(`The vector for ${where} has no usable direction. Its cosine is undefined. Edit ${bad === 0 ? "the question" : "the page and run both blocks again"}.`);
    }
    const [query, ...rest] = vectors;
    const scores = rest.map((v) => cosine(query, v));
    came.set(answer, { query: want.query, passages, alone: ranked(scores.slice(0, passages.length)), within: ranked(scores.slice(passages.length)) });
    return answer;
  },
  draw(box, answer, request, ctx) {
    const [want, doc] = [asked.get(request), docOf(answer)];
    if (!want || !doc) throw new Error("this answer came without the vectors of its passages");
    const some = doc.passages.length > 0;
    const drawn = some ? figure(doc) : el("p", { class: "turbo-note", text: NOTHING });
    box.replaceChildren(some ? el("p", { class: "turbo-note turbo-where", text: contextNote(doc, want.model, where(ctx.served, want.model)) }) : "", drawn);
    staleWhenKept(box, want.graph, drawn, request.graph);
  },
});

let figures = 0;

/** The figure: the narration, the list of the passages, the clock and the reading line, then the table with every passage. */
function figure(doc: ContextDoc): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `cx-${++figures}`;
  const frames = contextStory(doc);
  const list = contextList(doc.passages, Math.min(ROWS, doc.passages.length), climber(doc), "The passages, in the order of their cosine to the question");

  const rows = contextRows(doc);
  const rowEls = rows.map(({ cells }) => el("tr", {}, el("th", { scope: "row", class: "cx-full", text: cells[0] }), el("td", { class: "cx-full", text: cells[1] }), cells.slice(2).map((v) => el("td", { class: "num", text: v }))));
  const head = [
    el("tr", {}, ["passage", "context"].map((h) => el("th", { scope: "col", rowspan: "2", text: h })), ["by itself", "in context"].map((h) => el("th", { scope: "colgroup", colspan: "2", text: h }))),
    el("tr", {}, ["place", "cosine", "place", "cosine"].map((h) => el("th", { scope: "col", text: h }))),
  ];
  const table = el("table", { class: "turbo-matrix cx-table", "aria-labelledby": `${id}-t` }, el("thead", {}, head), el("tbody", {}, rowEls));
  const tableBox = el("div", { class: "turbo-scroll cx-scroll", tabindex: "0", role: "group", "aria-label": "The passages, one per row" }, table);

  const told = narrated<number>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "Two rankings of the passages",
      idle: IDLE,
      readings: doc.passages.flatMap((_, i) => [passageReads(doc, i, false), passageReads(doc, i, true, false), passageReads(doc, i, true)]),
      reads: (passage, frame) => passageReads(doc, passage, frames[frame].context, frames[frame].scored),
      show: (frame, ms) => list.show(frames[frame], ms),
      light(passage) {
        list.light(passage);
        rowEls.forEach((tr, k) => tr.classList.toggle("lit", rows[k].passage === passage));
      },
    },
    reduced,
  );
  list.onPoint((passage, by) => told.point(passage, howOf(by)));
  rowWalk(tableBox, rowEls, (i, by) => told.point(i === null ? null : rows[i].passage, howOf(by)));

  return el(
    "div",
    { class: "rc-figure" },
    el("div", { class: "turbo-stage cx-stage" }, el("p", { class: "cx-query" }, "Question: ", el("q", { text: doc.query })), told.says, list.root, told.clock, told.line),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id: `${id}-t`, text: tableSays(doc) }), tableBox),
  );
}
