// `turbo run cuts`: the lesson's paragraphs through
// `AnalyzeDocumentProgressive` with a chunk budget, and the answer
// drawn as a row of sentences with the cost of every boundary between
// them and two rows of chunks under it: greedy chunking, and optimal
// chunking, which is the server's. A budget slider works both rows out
// again from the server's boundary costs and token counts, and a button
// asks the server for its own chunks at that budget.

import { Code, ConnectError } from "@connectrpc/connect";
import { el } from "../../dom.js";
import { AnalysisService, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent, type CapabilitiesResponse } from "../../gen/turbo_analysis_pb.js";
import { budgetOf, cutsOf, fill, solve, type Budget, type Plan } from "../../viz/cuts.js";
import { chunkReads, list, sentenceReads, serverCuts, serverReads, serverStory, sliderSays, spanWords, splitsAt, story, tokensOf, type CutFrame } from "../../viz/cutstory.js";
import { analyzed, typedOf } from "../analysis.js";
import { clock, readingTimes } from "../clock.js";
import type { Context, Settings } from "../contract.js";
import { recipe } from "../contract.js";
import { cutDoc, cutOff, cutPicks, cutRequest, type CutDoc, type ServerChunk } from "../cutdoc.js";
import { postKeys, strip, type Chunks, type Pointed, type RowName } from "../cutstrip.js";
import { rowWalk, type RowWalk } from "../rowwalk.js";
import { readIn } from "../readbar.js";
import { where } from "../devices.js";

/** How long a frame stays while the figure plays, and how long a move takes. */
const FRAME_MS = 3200;
const MOVE_MS = 900;
/** The slider's range. */
export const LOW = 16;
export const HIGH = 256;

/** The settings each request was made from, for the button that asks again. */
const made = new WeakMap<AnalyzePipelineRequest, Settings>();

/** Whether a plan is the server's chunks: the same sentences in each chunk and the same cost. */
export function agrees(plan: Plan, chunks: ServerChunk[]): boolean {
  return plan.pieces.length === chunks.length && plan.pieces.every((p, k) => p.start === chunks[k].start && p.end === chunks[k].end && p.cost === chunks[k].cost);
}

/** The slider's top: 256, or the model's window when it is smaller. */
export function highest(served: CapabilitiesResponse | null, model: string): number {
  const limit = served?.bundles.find((b) => b.name === model)?.contextLimit ?? 0;
  return limit > 0 ? Math.max(LOW, Math.min(HIGH, limit)) : HIGH;
}

/** What the line under the slider says of the server's chunks at `max`: where it splits the text, the total, and whether the page has the same. */
export function askedSays(max: number, server: ServerChunk[], page: Plan): string {
  const total = server.reduce((s, c) => s + c.cost, 0);
  const cuts = serverCuts(server);
  const same = agrees(page, server);
  // Where the two differ, every split is named, however many there are.
  const where = !cuts.length ? "keeps the whole text in one chunk" : `splits the text ${same ? splitsAt(cuts) : `after ${list(cuts)}`}`;
  const head = `At a budget of ${max} the server ${where}, for a total of ${total}`;
  if (same) return `${head}: the same as the page.`;
  const mine = cutsOf(page);
  return `${head}. The page's calculation ${mine.length ? `splits it after ${list(mine)}` : "keeps it in one chunk"}, for ${page.total}. The figure now shows the server's chunks.`;
}

/** Why an ask of the server failed, in plain words with its own message. */
export function failedSays(e: unknown): string {
  if (e instanceof ConnectError) {
    const refused = [Code.InvalidArgument, Code.FailedPrecondition, Code.OutOfRange, Code.ResourceExhausted, Code.PermissionDenied].includes(e.code);
    return refused ? `The server refused the request: ${e.rawMessage}` : `The call failed: ${e.rawMessage}`;
  }
  return `The call failed: ${e instanceof Error ? e.message : String(e)}`;
}

const asChunks = (p: Plan): Chunks => ({ chunks: p.pieces, total: p.total });
const serverChunks = (cs: ServerChunk[]): Chunks => ({ chunks: cs, total: cs.reduce((s, c) => s + c.cost, 0) });

export const cuts = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  off: cutOff,
  picks: cutPicks,
  request(settings, ctx) {
    const request = cutRequest(settings, ctx);
    made.set(request, settings);
    return request;
  },
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer, request, ctx) {
    const doc = cutDoc(typedOf(answer));
    if (!doc.sentences.length) throw new Error("The server found no sentence in the text.");
    const max = request.chunkBudget?.maxTokens ?? 0;
    if (!(max > 0)) throw new Error("the request has no chunk budget");
    // A model that adds tokens of its own to every chunk (a BERT-style model's two marks) has them counted in each chunk, as the server does.
    const budget = budgetOf(max, doc.overhead);
    const best = solve(doc.units, budget);
    const covered = doc.parents <= 1 && agrees(best, doc.chunks);
    const on = where(ctx.served, request.model);
    const count = (k: number, one: string, many: string): string => `${k} ${k === 1 ? one : many}`;
    const note = el("p", {
      class: "turbo-note turbo-where",
      text: `${request.model} answered${on ? ` on ${on}` : ""}: ${count(doc.sentences.length, "sentence", "sentences")}, ${count(tokensOf(doc), "token", "tokens")}, ${count(doc.chunks.length, "chunk", "chunks")} at a budget of ${max}.`,
    });
    box.replaceChildren(note, figure(box, doc, budget, covered, request, ctx));
  },
});

/** The figure: the strip with its narration, clock, slider and tables. */
function figure(box: HTMLElement, doc: CutDoc, start: Budget, covered: boolean, request: AnalyzePipelineRequest, ctx: Context): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const ms = (t: number): number => (reduced ? 0 : t);
  const settings = made.get(request);
  let budget = start;
  let fillPlan = fill(doc.units, budget);
  let bestPlan = solve(doc.units, budget);
  /** What the second row shows: the page's calculation, or the server's chunks when it was asked and gave others. */
  let shownBest: Chunks = covered ? asChunks(bestPlan) : serverChunks(doc.chunks);
  let frames: CutFrame[] = covered ? story(doc, budget, fillPlan, bestPlan) : serverStory(doc, budget);
  let at = 0;
  let moved = false;
  const says = el("p", { class: "turbo-says turbo-cut-says", role: "status" });
  const idle = "Point at a sentence or a chunk, or focus the text and use the arrow keys, to read about it.";
  const pointed = el("p", { class: "turbo-pointed", text: idle });
  const text = { tokens: doc.tokens, prices: doc.units.cut, reasons: doc.reasons, heading: doc.heading };
  const labels = covered ? { fill: "greedy chunking", best: "optimal chunking" } : { fill: null, best: "the server's chunks" };
  const lane = strip(text, labels);

  // The tables, one for each row of chunks, or the server's alone.
  const tableOf = (row: RowName): { root: HTMLElement; fillRows(c: Chunks, caption: string, split: boolean): void; light(k: number | null): void } => {
    const caption = el("caption");
    const head = el("thead");
    const body = el("tbody");
    const foot = el("tfoot");
    const table = el("table", { class: "turbo-matrix turbo-cut-table" }, caption, head, body, foot);
    let rows: HTMLElement[] = [];
    const root = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": `${row === "fill" ? "Greedy chunking" : covered ? "Optimal chunking" : "The server's chunks"}, chunk by chunk` }, table);
    // The table is one Tab stop: the arrow keys on its box walk its rows.
    const walk: RowWalk = rowWalk(root, [], (k) => aim(k === null ? null : { kind: "chunk", row, k }));
    return {
      root,
      fillRows(c, words, split) {
        const own = budget.overhead > 0 ? ` The tokens of a chunk include the ${budget.overhead} the model adds to it.` : "";
        caption.textContent = words + own;
        const heads = split ? ["#", "sentences", "tokens", "boundary", "penalty", "cost"] : ["#", "sentences", "tokens", "cost"];
        head.replaceChildren(el("tr", {}, heads.map((h) => el("th", { scope: "col", text: h }))));
        rows = c.chunks.map((chunk, k) => {
          const p = chunk as Partial<Plan["pieces"][number]> & ServerChunk;
          const last = k === c.chunks.length - 1;
          const cells = split
            ? [String(chunk.tokens) + (chunk.over ? " (over)" : ""), last ? "0" : String(p.closing ?? ""), String(p.size ?? ""), String(chunk.cost)]
            : [String(chunk.tokens) + (chunk.over ? " (over)" : ""), String(chunk.cost)];
          return el("tr", {}, el("th", { scope: "row", text: String(k + 1) }), el("td", { text: spanWords(chunk.start, chunk.end).replace(/^sentences? /, "") }), cells.map((v) => el("td", { class: "cell", text: v })));
        });
        body.replaceChildren(...rows);
        walk.rows(rows);
        // The sums of the columns, as the lesson's own table gives them.
        const sum = (f: (c: Chunks["chunks"][number]) => number): string => String(c.chunks.reduce((t, x) => t + f(x), 0));
        const totals = split
          ? [sum((x) => x.tokens), sum((x) => (x as Partial<Plan["pieces"][number]>).closing ?? 0), sum((x) => (x as Partial<Plan["pieces"][number]>).size ?? 0), sum((x) => x.cost)]
          : [sum((x) => x.tokens), sum((x) => x.cost)];
        foot.replaceChildren(el("tr", {}, el("th", { scope: "row", colspan: "2", text: "total" }), totals.map((v) => el("td", { class: "cell", text: v }))));
      },
      light(k) {
        rows.forEach((r, i) => r.classList.toggle("lit", i === k));
      },
    };
  };
  const fillTable = covered ? tableOf("fill") : null;
  const bestTable = tableOf("best");
  function differs(): boolean {
    return covered && shownBest.chunks.length > 0 && !("size" in shownBest.chunks[0]);
  }

  const readOf = (p: Pointed | null): string => {
    if (!p) return idle;
    if (p.kind === "sentence") return sentenceReads(doc, p.i);
    if (p.row === "fill") {
      const piece = fillPlan.pieces[p.k];
      return piece ? chunkReads("Greedy chunking", p.k, piece, p.k === fillPlan.pieces.length - 1, budget) : idle;
    }
    const chunk = shownBest.chunks[p.k];
    if (!chunk) return idle;
    if ("size" in chunk) return chunkReads("Optimal chunking", p.k, chunk as Plan["pieces"][number], p.k === shownBest.chunks.length - 1, budget);
    return serverReads(p.k, chunk as ServerChunk, budget);
  };
  const point = (p: Pointed | null): void => {
    readIn(pointed, readOf(p), idle);
    fillTable?.light(p?.kind === "chunk" && p.row === "fill" ? p.k : null);
    bestTable.light(p?.kind === "chunk" && p.row === "best" ? p.k : null);
  };
  lane.onPoint(point);
  function aim(p: Pointed | null): void {
    lane.light(p);
    point(p);
  }

  const fillTables = (): void => {
    if (fillTable) fillTable.fillRows(asChunks(fillPlan), `Greedy chunking at a budget of ${budget.max}: total cost ${fillPlan.total}.`, true);
    const own = covered && !differs();
    bestTable.fillRows(shownBest, `${own ? "Optimal chunking" : "The server's chunks"} at a budget of ${budget.max}: total cost ${shownBest.total}.`, own);
  };
  const drawPlans = (t: number): void => {
    lane.plans(budget.max, budget.target, covered ? asChunks(fillPlan) : null, shownBest, ms(t));
    fillTables();
  };
  drawPlans(0);

  const show = (t: number): void => {
    says.textContent = moved ? says.textContent : frames[at].says;
    lane.show(frames[at], ms(t));
  };
  let first = true;
  const times = readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS);
  const ticker = clock(
    frames.length,
    (frame) => {
      at = frame;
      moved = false;
      show(first ? 600 : MOVE_MS);
      first = false;
    },
    { ms: FRAME_MS, times, label: "Chunking the text", reduced, autoplay: true },
  );
  const legend = el(
    "p",
    { class: "turbo-legend turbo-cut-legend" },
    postKeys(doc.reasons, doc.heading),
    el("span", {}, el("i", { class: "turbo-cut-key mark" }), "the text is split here"),
  );
  const stage = el("div", { class: "turbo-stage turbo-cut-stage" }, says, lane.root, legend, ticker, pointed);
  const tables = el("div", { class: "turbo-cut-tables" }, fillTable?.root ?? null, bestTable.root);
  if (!covered || !settings) return el("div", { class: "turbo-cuts" }, stage, tables);

  // The budget slider and the button that asks the server.
  const top = highest(ctx.served, request.model);
  const startAt = String(Math.min(top, Math.max(LOW, start.max)));
  const slider = el("input", { type: "range", min: String(LOW), max: String(top), step: "1", value: startAt, "aria-label": "Budget, in tokens" });
  // The box beside it takes the number itself: a single token is hard to land on with a pointer, and a phone has no arrow keys.
  const value = el("input", { type: "number", class: "turbo-cut-number", min: String(LOW), max: String(top), step: "1", value: startAt, inputmode: "numeric", "aria-label": "Budget, in tokens" });
  const ask = el("button", { type: "button", class: "turbo-cut-ask" });
  const asked = el("p", { class: "turbo-cut-asked", role: "status" });
  /** What the server gave at each budget asked, while this answer is on the page. */
  const known = new Map<number, { chunks: ServerChunk[]; says: string }>([[start.max, { chunks: doc.chunks, says: askedSays(start.max, doc.chunks, bestPlan) }]]);
  let asking: AbortController | null = null;
  const setBudget = (max: number): void => {
    budget = budgetOf(max, doc.overhead);
    fillPlan = fill(doc.units, budget);
    bestPlan = solve(doc.units, budget);
    const k = known.get(max);
    shownBest = k && !agrees(bestPlan, k.chunks) ? serverChunks(k.chunks) : asChunks(bestPlan);
    // Replay follows the plans on screen. Until an answer arrives, the
    // page alone is responsible for the proposed cuts.
    frames = story(doc, budget, fillPlan, bestPlan, !!k);
    if (k && differs()) frames[frames.length - 1].says = k.says;
    times.splice(0, times.length, ...readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS));
    if (value.value !== String(max)) value.value = String(max);
    if (slider.value !== String(max)) slider.value = String(max);
    ask.textContent = `Ask the server at ${max}`;
    ask.disabled = !!k || asking !== null;
    asked.textContent = k ? k.says : "";
  };
  setBudget(Number(slider.value));
  /** A budget the box holds as typed, or null while it is not a whole number in the slider's range. */
  const typed = (): number | null => {
    const v = Number(value.value);
    return value.value !== "" && Number.isInteger(v) && v >= LOW && v <= top ? v : null;
  };
  const moveTo = (max: number): void => {
    asking?.abort();
    asking = null;
    setBudget(max);
    // The figure goes to its last frame, and the narration says what the budget did.
    const summary = differs() ? asked.textContent : sliderSays(budget.max, fillPlan, bestPlan);
    const last = ticker.querySelector<HTMLInputElement>("input[type=range]");
    if (last && Number(last.value) !== frames.length - 1) {
      last.value = String(frames.length - 1);
      last.dispatchEvent(new Event("input"));
    }
    moved = true;
    says.textContent = summary;
    drawPlans(MOVE_MS);
    point(null);
  };
  slider.addEventListener("input", () => moveTo(Number(slider.value)));
  value.addEventListener("input", () => {
    const v = typed();
    if (v !== null && v !== budget.max) moveTo(v);
  });
  // A number left out of range or half typed goes back to the budget the figure shows.
  value.addEventListener("change", () => {
    if (typed() === null) value.value = String(budget.max);
  });

  // An ask in flight ends when the block runs again (the figure leaves the box) or the page is left.
  const gone = (): void => asking?.abort();
  new MutationObserver((_, watch) => {
    if (!root.isConnected || !box.contains(root)) {
      gone();
      watch.disconnect();
    }
  }).observe(box, { childList: true });
  addEventListener("pagehide", gone, { once: true });
  ctx.signal.addEventListener("abort", gone, { once: true });

  ask.addEventListener("click", async () => {
    const max = Number(slider.value);
    const mine = new AbortController();
    asking = mine;
    ask.disabled = true;
    asked.textContent = `Asking the server for its chunks at a budget of ${max}.`;
    try {
      const answer = await analyzed(cutRequest(settings, ctx, max), { ...ctx, signal: mine.signal });
      if (mine.signal.aborted) return;
      const d = cutDoc(typedOf(answer));
      const page = solve(doc.units, budgetOf(max, doc.overhead));
      known.set(max, { chunks: d.chunks, says: askedSays(max, d.chunks, page) });
      asking = null;
      if (Number(slider.value) === max) {
        setBudget(max);
        if (moved && differs()) says.textContent = asked.textContent;
        if (!moved) show(0);
        drawPlans(MOVE_MS);
      }
    } catch (e) {
      if (mine.signal.aborted) return;
      asking = null;
      if (Number(slider.value) === max) {
        asked.textContent = failedSays(e);
        ask.disabled = false;
      }
    }
  });

  const dials = el("div", { class: "turbo-dials turbo-cut-dials" }, el("span", { class: "turbo-cut-label", text: "Budget" }), slider, value, ask);
  const root = el("div", { class: "turbo-cuts" }, stage, dials, asked, tables);
  return root;
}
