// Chunks from a single MiniLM window, beside the same chunks each in a row
// of its own: the cosine of every pair, or with a `query` the ranking
// against it. The graph supplies the cuts, the text and the pieces.
import { el } from "../../dom.js";
import { AnalysisService, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { cosine } from "../../vectors.js";
import { askedReads, askedRows, askedStory, chunkReads, pairReads, pairRows, windowStory, type AskedDoc, type Pair, type PooledDoc } from "../../viz/pooledstory.js";
import { analyzed, annotationsOf, finalOf, spanOf, typedOf } from "../analysis.js";
import { embedded } from "../book.js";
import { recipe } from "../contract.js";
import { cutOff, cutPicks, cutRequest } from "../cutdoc.js";
import { where } from "../devices.js";
import { howOf, narrated } from "../narrated.js";
import { rankFigure } from "../ranklist.js";
import { rowWalk } from "../rowwalk.js";
import { windowView } from "../windowview.js";

const steps = ["turbo-structure:blocks", "turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo:structure-boundaries", "turbo:subwords", "turbo:chunker", "turbo:chunk-vectors"];
/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 5200;
const MOVE_MS = 900;

interface Result {
  pooled: PooledDoc;
  asked: AskedDoc | null;
}
const got = new WeakMap<AnalyzeProgressiveEvent, Result>();
const questions = new WeakMap<AnalyzePipelineRequest, string>();

/** ProjectChunks returns the upper triangle in row order, without the diagonal. */
export function compared(items: number[], together: number[], separate: Float32Array[]): Pair[] {
  const n = items.length;
  if (together.length !== n * (n - 1) / 2 || separate.length !== n || !together.every(Number.isFinite)) {
    throw new Error("The server did not return all the pairs.");
  }
  if (separate.some((v) => !v.every(Number.isFinite) || v.length !== separate[0].length || v.every((x) => x === 0))) {
    throw new Error("Each chunk needs a finite, nonzero vector.");
  }
  const pairs: Pair[] = [];
  for (let a = 0; a < n; a++) {
    for (let b = a + 1; b < n; b++) {
      pairs.push({ a, b, together: together[pairs.length], apart: cosine(separate[a], separate[b]) });
    }
  }
  return pairs;
}

export const pooled = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  off(settings, ctx) {
    return cutOff(settings, ctx) ? "This comparison needs all-minilm-l6-v2. Follow Setting up below to import MiniLM and start the workbench." : "";
  },
  lead: true,
  picks: (settings, ctx) => [...(settings.one("query") === undefined ? [] : [{ kind: "line" as const, key: "query", label: "The question", value: settings.one("query") ?? "" }]), ...cutPicks(settings, ctx)],
  request(settings, ctx) {
    const request = cutRequest(settings, ctx);
    request.profile = "";
    request.steps = [...steps];
    request.typedResult!.chunkText = true;
    const query = settings.one("query")?.trim();
    if (query === "") throw new Error("there is no question: write one in the box");
    if (query) questions.set(request, query);
    return request;
  },
  async call(request, ctx) {
    const event = await analyzed(request, ctx);
    const typed = typedOf(event);
    const pieces = annotationsOf(typed, "turbo:subwords").map((a) => ({ ...spanOf(a), text: a.value.case === "subword" ? a.value.value.surface : "" }));
    const chunks: { text: string; pieces: string[] }[] = [];
    const items: number[] = [];
    for (const [i, annotation] of annotationsOf(typed, "turbo:chunks").entries()) {
      if (annotation.value.case !== "chunk") throw new Error("Expected a chunk.");
      const c = annotation.value.value;
      if (c.level !== 0) continue;
      if (c.overBudget || !c.text) throw new Error("Shorten the sentences to fit the chunk budget.");
      const { start, end } = spanOf(annotation);
      chunks.push({ text: c.text, pieces: pieces.filter((p) => p.start >= start && p.end <= end).map((p) => p.text) });
      items.push(i);
    }
    if (items.length < 2 || items.length > 8) throw new Error("Use a document that makes two to eight chunks.");
    const bundle = ctx.served?.bundles.find((b) => b.name === request.model);
    if (!bundle || request.model !== "all-minilm-l6-v2" || pieces.length + 2 > bundle.contextLimit) {
      throw new Error("Use all-minilm-l6-v2 and a document that fits in one window.");
    }
    const query = questions.get(request);
    const { pairwise, projection, query: near } = await ctx.clients.analysis.projectChunks({ graph: finalOf(event).graph, pairwise: { level: 0 }, query }, { signal: ctx.signal });
    if (!pairwise || pairwise.items.length !== items.length || items.some((item, i) => item !== pairwise.items[i])) {
      throw new Error("Each chunk needs a nonzero vector.");
    }
    // MiniLM has no prompt for a question, so it goes in a row beside the chunks.
    const vectors = await embedded(request.model, [...chunks.map((c) => c.text), ...(query ? [query] : [])], ctx);
    const [separate, question] = [vectors.slice(0, chunks.length), vectors[chunks.length]];
    const pairs = compared(items, pairwise.cosines, separate);
    let asked: AskedDoc | null = null;
    if (query) {
      const at = new Map(projection?.points.map((p, i) => [p.item, near?.cosines[i]]));
      const together = items.map((item) => at.get(item));
      if (!together.every((c) => c !== undefined && Number.isFinite(c))) throw new Error("The server did not place the question among the chunks.");
      asked = { query, chunks: chunks.map((c) => c.text), apart: separate.map((v) => cosine(question, v)), together: together as number[] };
    }
    got.set(event, { pooled: { chunks, pieces: pieces.length, pairs }, asked });
    return event;
  },
  draw(box, event, request, ctx) {
    const result = got.get(event);
    if (!result) throw new Error("The comparison needs the live replies.");
    const { pooled: doc, asked } = result;
    const model = [request.model, where(ctx.served, request.model)].filter(Boolean).join(" on ");
    box.replaceChildren(el("p", { class: "turbo-note turbo-where", text: `${model}. ${doc.pieces} pieces in one window, ${doc.chunks.length} chunks.` }), asked ? ranking(asked) : figure(doc));
  },
});

/** The figure of a block with a question. */
const ranking = (doc: AskedDoc): HTMLElement =>
  el("div", {}, el("p", { class: "cx-query" }, "Question: ", el("q", { text: doc.query })), rankFigure({
    frames: askedStory(doc),
    heads: ["#", "chunk", "cosine"],
    label: "The chunks, in the order of their cosine to the question",
    plays: "Two rankings of the same chunks",
    idle: "Point at a chunk to read both of its cosines and places.",
    reads: (i) => askedReads(doc, i),
    caption: "The cosine of each chunk to the question, and its place, both ways",
    columns: ["chunk", "apart", "together"],
    rows: askedRows(doc),
  }));

let figures = 0;

/** What a reader can point at: a pair in the table, or a chunk in the picture. */
type Focus = { pair: number } | { chunk: number };

function figure(doc: PooledDoc): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `pw-${++figures}`;
  const frames = windowStory(doc);
  const view = windowView(doc);
  const rows = pairRows(doc).map(([name, ...scores]) => el("tr", {}, el("th", { scope: "row", text: name }), scores.map((text) => el("td", { class: "num", text }))));
  const head = el("thead", {}, el("tr", {}, ["chunks", "apart", "together"].map((text) => el("th", { scope: "col", text }))));
  const box = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The cosine of each pair of chunks" }, el("table", { class: "turbo-matrix vt-table", "aria-labelledby": id }, head, el("tbody", {}, rows)));
  const pairOf = (i: number | null): number[] => (i === null ? [] : [doc.pairs[i].a, doc.pairs[i].b]);
  const told = narrated<Focus>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "Chunks apart, then in one window",
      idle: "Point at a chunk to count its pieces, or at a pair in the table to find its two chunks.",
      readings: [...doc.pairs.map((_, i) => pairReads(doc, i)), ...doc.chunks.map((_, i) => chunkReads(doc, i))],
      reads: (focus) => ("pair" in focus ? pairReads(doc, focus.pair) : chunkReads(doc, focus.chunk)),
      show: (frame) => view.show(frames[frame]),
      light(focus, frame) {
        const pair = focus === null ? frames[frame].pair : "pair" in focus ? focus.pair : null;
        view.light(focus !== null && "chunk" in focus ? [focus.chunk] : pairOf(pair));
        rows.forEach((tr, i) => tr.classList.toggle("lit", i === pair));
      },
    },
    reduced,
  );
  view.onPoint((chunk, by) => told.point(chunk === null ? null : { chunk }, howOf(by)));
  rowWalk(box, rows, (pair, by) => told.point(pair === null ? null : { pair }, howOf(by)));
  return el(
    "div",
    { class: "rc-figure pooled-result" },
    el("div", { class: "turbo-stage rk-stage" }, told.says, view.root, told.clock, told.line),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id, text: `The cosine of each of the ${doc.pairs.length} pairs of chunks, both ways` }), box),
  );
}
