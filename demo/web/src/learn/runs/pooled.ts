// Compare pairs in a single MiniLM window with the same pairs after
// giving each chunk its own row. The graph supplies both cuts and text.
import { el } from "../../dom.js";
import { AnalysisService, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { cosine } from "../../vectors.js";
import { analyzed, annotationsOf, finalOf, typedOf } from "../analysis.js";
import { embedded } from "../book.js";
import { recipe } from "../contract.js";
import { cutOff, cutPicks, cutRequest } from "../cutdoc.js";
import { where } from "../devices.js";
import { rowWalk } from "../rowwalk.js";
import { readIn } from "../readbar.js";

const steps = ["turbo-structure:blocks", "turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo:structure-boundaries", "turbo:subwords", "turbo:chunker", "turbo:chunk-vectors"];
interface Pair {
  a: number;
  b: number;
  together: number;
  apart: number;
}
interface Chunk {
  text: string;
  modelTokens: number;
}
interface Result {
  chunks: Chunk[];
  pieces: number;
  pairs: Pair[];
}
const got = new WeakMap<AnalyzeProgressiveEvent, Result>();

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
  picks: cutPicks,
  request(settings, ctx) {
    const request = cutRequest(settings, ctx);
    request.profile = "";
    request.steps = [...steps];
    request.typedResult!.chunkText = true;
    return request;
  },
  async call(request, ctx) {
    const event = await analyzed(request, ctx);
    const typed = typedOf(event);
    const pieces = annotationsOf(typed, "turbo:subwords").length;
    const chunks: Chunk[] = [];
    const items: number[] = [];
    for (const [i, annotation] of annotationsOf(typed, "turbo:chunks").entries()) {
      if (annotation.value.case !== "chunk") throw new Error("Expected a chunk.");
      const c = annotation.value.value;
      if (c.level !== 0) continue;
      if (c.overBudget || !c.text) throw new Error("Shorten the sentences to fit the chunk budget.");
      chunks.push(c);
      items.push(i);
    }
    if (items.length < 2 || items.length > 8) throw new Error("Use a document that makes two to eight chunks.");
    const bundle = ctx.served?.bundles.find((b) => b.name === request.model);
    if (!bundle || request.model !== "all-minilm-l6-v2" || pieces + 2 > bundle.contextLimit) {
      throw new Error("Use all-minilm-l6-v2 and a document that fits in one window.");
    }
    const { pairwise } = await ctx.clients.analysis.projectChunks({ graph: finalOf(event).graph, pairwise: { level: 0 } }, { signal: ctx.signal });
    if (!pairwise || pairwise.items.length !== items.length || items.some((item, i) => item !== pairwise.items[i])) {
      throw new Error("Each chunk needs a nonzero vector.");
    }
    const separate = await embedded(request.model, chunks.map((c) => c.text), ctx);
    got.set(event, { chunks, pieces, pairs: compared(items, pairwise.cosines, separate) });
    return event;
  },
  draw(box, event, request, ctx) {
    const result = got.get(event);
    if (!result) throw new Error("The comparison needs the live replies.");
    const { pieces, chunks, pairs } = result;
    const idle = "Point at a pair or walk the rows with the arrow keys to see the chunks.";
    const reading = el("p", { class: "turbo-pointed", "aria-live": "polite", text: idle });
    const blocks = chunks.map((c, i) => el("li", {}, el("strong", { text: String(i + 1) }), " ", c.text));
    const rows = pairs.map((p) => el("tr", {}, el("th", { scope: "row", text: `${p.a + 1} and ${p.b + 1}` }),
      ...[p.together, p.apart].map((score) => el("td", { class: "cell", text: score.toFixed(4), style: `background-color:rgba(65,157,161,${Math.max(0, score) * 0.32})` }))));
    const head = el("thead", {}, el("tr", {}, ["Chunks", "Together", "Apart"].map((text) => el("th", { scope: "col", text }))));
    const matrix = el("table", { class: "turbo-matrix", "aria-label": "Cosines of chunk pairs" }, head, el("tbody", {}, rows));
    const scroll = el("div", { class: "turbo-scroll", tabindex: "0", role: "region", "aria-label": "Chunk pairs" }, matrix);
    rowWalk(scroll, rows, (k) => {
      const p = k === null ? null : pairs[k];
      blocks.forEach((b, i) => b.classList.toggle("paired", i === p?.a || i === p?.b));
      rows.forEach((r, i) => r.classList.toggle("lit", i === k));
      readIn(reading, p ? `Chunks ${p.a + 1} and ${p.b + 1}. Together ${p.together.toFixed(4)}, apart ${p.apart.toFixed(4)}.` : idle, idle);
    });
    const model = [request.model, where(ctx.served, request.model)].filter(Boolean).join(" on ");
    box.replaceChildren(el("div", { class: "pooled-result" },
      el("p", { class: "turbo-note", text: `${model}. ${pieces} pieces in one window, ${chunks.length} chunks.` }),
      el("ol", { class: "pooled-cuts" }, blocks), reading, scroll));
  },
});
