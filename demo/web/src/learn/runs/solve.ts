// `turbo run solve`: the same analysis as `run cuts`, and how the
// lowest total cost is found. The page does the server's calculation
// again from the boundary costs and token counts it returned
// (viz/cuts.ts). When that gives the server's own chunks, the figure
// plays the table of lowest costs being filled, last sentence first, and
// then read from the front. When it does not, the figure shows only the
// server's chunks and plays nothing. The table is under the figure.

import { el } from "../../dom.js";
import type { AnalyzePipelineRequest, AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { AnalysisService } from "../../gen/turbo_analysis_pb.js";
import { budgetOf, plans, run, solve, type Solved } from "../../viz/cuts.js";
import { serverOnlySays } from "../../viz/cutstory.js";
import { agrees, endWord, grouped, story, withinWords } from "../../viz/solvestory.js";
import { analyzed, typedOf } from "../analysis.js";
import { clock, readingTimes } from "../clock.js";
import { recipe } from "../contract.js";
import { cutDoc, cutOff, cutPicks, cutRequest, MAX_TOKENS, type CutDoc } from "../cutdoc.js";
import { where } from "../devices.js";
import { postKeys } from "../cutstrip.js";
import { rowWalk } from "../rowwalk.js";
import { readIn } from "../readbar.js";
import { IDLE, serverFigure, solveFigure } from "../solvetable.js";

/** How long a frame stays while the figure plays, and how long the picture takes to move to it. */
const FRAME_MS = 3400;
const MOVE_MS = 1500;

/** Whether the block can play the table: one section, and `solve` gives the server's chunks at the same costs. */
export function playable(doc: CutDoc, s: Solved): boolean {
  return doc.parents <= 1 && agrees(s, doc.chunks);
}

/** `4, 8 and 12`. */
function listed(items: number[]): string {
  if (items.length < 2) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/** The line under the table that says where the text is split and the total cost. */
export function cutsLine(s: Solved): string {
  const cuts = s.pieces.slice(0, -1).map((p) => p.end);
  if (!cuts.length) return `One chunk for the whole text: total cost ${s.total}.`;
  return `Split after ${cuts.length === 1 ? "sentence" : "sentences"} ${listed(cuts)}: total cost ${s.total}.`;
}

/** The line under the table that counts the candidates it compared, and the ways to split the text that it stands for. */
export function countLine(s: Solved, ways: bigint): string {
  const compared = `${s.priced} candidate ${s.priced === 1 ? "chunk" : "chunks"} compared.`;
  const within = withinWords(s);
  if (ways === 1n) return `${compared} One way to split the text ${within}.`;
  const count = ways > 1_000_000_000_000n ? "More than a million million" : grouped(ways);
  return `${compared} ${count} ways to split the text ${within}.`;
}

export const solveRun = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  off: cutOff,
  picks: cutPicks,
  request: (settings, ctx) => cutRequest(settings, ctx),
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer, request, ctx) {
    const doc = cutDoc(typedOf(answer));
    const n = doc.tokens.length;
    if (!n) throw new Error("The server found no sentence in the text, so there is nothing to split.");
    const max = request.chunkBudget?.maxTokens || MAX_TOKENS;
    // A model that adds tokens of its own to every chunk (a BERT-style model's two marks) has them counted in each chunk, as the server does.
    const budget = budgetOf(max, doc.overhead);
    const s = solve(doc.units, budget);
    const on = where(ctx.served, request.model);
    const tokens = run(doc.units, 0, n);
    const note = el("p", {
      class: "turbo-note turbo-where",
      text: `${request.model} answered${on ? ` on ${on}` : ""}: ${n} ${n === 1 ? "sentence" : "sentences"}, ${tokens} tokens, a budget of ${max}.`,
    });
    box.replaceChildren(note, playable(doc, s) ? figure(doc, s, plans(doc.units, budget), max) : serverOnly(doc, max));
  },
});

const swatch = (cls: string): HTMLElement => el("i", { class: `turbo-swatch ${cls}` });
const scroll = (label: string, table: HTMLElement): HTMLElement => el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": label }, table);

/** The figure with its narration, legend, clock and reading line, then the table as it was filled. */
function figure(doc: CutDoc, s: Solved, ways: bigint, max: number): HTMLElement {
  const n = doc.tokens.length;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const frames = story(s, n, ways, max);
  const says = el("p", { class: "turbo-says turbo-solve-says", role: "status" });
  const pointed = el("p", { class: "turbo-pointed" });
  const pic = solveFigure(doc, s);

  // One row per sentence, in the order of the fill: the last sentence first.
  const rows = new Map<number, HTMLElement>();
  const body = el("tbody", {});
  for (let i = n - 1; i >= 0; i--) {
    const r = s.rows[i];
    const kept = r.tries[r.kept];
    const tr = el(
      "tr",
      {},
      el("th", { scope: "row", text: String(i + 1) }),
      el("td", { class: "cell", text: String(r.tries.length) }),
      el("td", { class: "cell", text: endWord(kept, n) }),
      el("td", { class: "cell", text: String(kept.piece.closing) }),
      el("td", { class: "cell", text: String(kept.piece.size) }),
      el("td", { class: "cell", text: String(kept.rest) }),
      el("td", { class: "cell total", text: String(r.best) }),
    );
    rows.set(i, tr);
    body.append(tr);
  }
  const head = ["from sentence", "candidates", "best end", "boundary", "penalty", "rest", "total"];
  const table = el(
    "table",
    { class: "turbo-matrix turbo-solve-table" },
    el("caption", { text: `The table at a budget of ${max}, in the order it was filled: last sentence first.` }),
    el("thead", {}, el("tr", {}, head.map((h) => el("th", { scope: "col", text: h })))),
    body,
  );

  const filling = el("p", { class: "turbo-legend turbo-solve-legend" });
  const reading = el("p", { class: "turbo-legend turbo-solve-legend" });
  let at = 0;
  pic.onRead((line, cell) => {
    readIn(pointed, line, IDLE);
    rows.forEach((r, i) => r.classList.toggle("pointed", i === cell));
  });
  const show = (ms: number): void => {
    const f = frames[at];
    says.textContent = f.says;
    rows.forEach((r, i) => r.classList.toggle("lit", f.kind === "start" && i === f.start));
    const read = f.kind === "walk" || f.kind === "count";
    filling.hidden = read;
    reading.hidden = !read;
    pic.show(f, reduced ? 0 : ms);
  };
  const ticker = clock(
    frames.length,
    (frame) => {
      at = frame;
      show(MOVE_MS);
    },
    { ms: FRAME_MS, times: readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS), label: "Filling the table", reduced, autoplay: true },
  );

  // The key names only the marks a frame draws: the candidates while the table fills, the chosen chunks once it is read.
  filling.append(
    el("span", {}, swatch("solve-try"), "a candidate chunk"),
    el("span", {}, swatch("solve-kept"), "the one with the lowest total"),
    el("span", {}, swatch("solve-rest"), "the rest, read from the table"),
    el("span", {}, swatch("solve-cell"), "an entry of the table"),
  );
  reading.append(
    el("span", {}, swatch("solve-piece"), "a chosen chunk"),
    el("span", {}, swatch("solve-cut"), "the text is split here"),
    el("span", {}, swatch("solve-hop"), "the next entry to read"),
  );
  const legend = el("div", { class: "turbo-solve-legends" }, filling, reading);
  const posts = el("p", { class: "turbo-legend turbo-cut-legend" }, postKeys(doc.reasons, doc.heading));
  // The table is one Tab stop: the arrow keys on its box walk its rows, last sentence first as it was filled.
  const tableBox = scroll("The table of lowest costs", table);
  const order = [...rows.keys()];
  rowWalk(tableBox, order.map((i) => rows.get(i)!), (k) => pic.point(k === null ? null : order[k]));
  return el(
    "div",
    { class: "turbo-solve" },
    el("div", { class: "turbo-stage" }, says, pic.root, posts, legend, ticker, pointed),
    tableBox,
    el("p", { class: "turbo-solve-sum", text: cutsLine(s) }),
    el("p", { class: "turbo-solve-sum", text: countLine(s, ways) }),
  );
}

/** The server's chunks alone, for a text the page's calculation does not cover. */
function serverOnly(doc: CutDoc, max: number): HTMLElement {
  const rows = doc.chunks.map((c, k) =>
    el(
      "tr",
      {},
      el("th", { scope: "row", text: String(k + 1) }),
      el("td", { class: "cell", text: c.end - c.start === 1 ? String(c.start + 1) : `${c.start + 1} to ${c.end}` }),
      el("td", { class: "cell", text: `${c.tokens}${c.over ? " (over)" : ""}` }),
      el("td", { class: "cell", text: String(c.cost) }),
    ),
  );
  const table = el(
    "table",
    { class: "turbo-matrix turbo-solve-table" },
    el("caption", { text: `The server's chunks at a budget of ${max}: total cost ${doc.total}.` }),
    el("thead", {}, el("tr", {}, ["#", "sentences", "tokens", "cost"].map((h) => el("th", { scope: "col", text: h })))),
    el("tbody", {}, rows),
  );
  return el(
    "div",
    { class: "turbo-solve" },
    el("div", { class: "turbo-stage" }, el("p", { class: "turbo-says turbo-solve-says", role: "status", text: serverOnlySays(doc) }), serverFigure(doc), el("p", { class: "turbo-legend turbo-cut-legend" }, postKeys(doc.reasons, doc.heading), el("span", {}, swatch("solve-cut"), "the text is split here"))),
    scroll("The server's chunks", table),
  );
}
