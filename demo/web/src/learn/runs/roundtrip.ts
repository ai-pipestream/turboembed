// `turbo run roundtrip`: the graph the first block of the lesson kept
// (learn/desk.ts) sent to `RoundTripDocumentGraph`, which reads it,
// builds the document again and writes it out. The figure is the tape
// (learn/tape.ts): the bytes sent as one strip cut into its parts, a
// lens on sixteen of them, the bytes that came back and a comparison of
// the two. The block may flip one bit of one byte before it sends
// (`change`), and a graph the server refuses is drawn, not failed.

import { create } from "@bufbuild/protobuf";
import { Code, ConnectError } from "@connectrpc/connect";
import { el } from "../../dom.js";
import { AnalysisService, DocumentGraphRequestSchema, type DocumentGraphRequest, type DocumentGraphResponse } from "../../gen/turbo_analysis_pb.js";
import { group } from "../../viz/streamstory.js";
import { changeOf, flipped, flipSays, IDLE, messageOf, statusOf, story, TABLE_HEAD, tableRows, type Outcome, type Story } from "../../viz/tapestory.js";
import { clock, readingTimes } from "../clock.js";
import { path, recipe, type Context, type Pick as Box, type Settings } from "../contract.js";
import { kept, missing, watch as watchDesk } from "../desk.js";
import { wireTree } from "../figures/wire.js";
import { rowWalk } from "../rowwalk.js";
import { readIn } from "../readbar.js";
import { tapeStage } from "../tape.js";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 3000;
const MOVE_MS = 1200;

/** The line over an answer drawn from a graph the first block has made again since. */
export const STALE = "The first block has run again since. Run this block again for its new graph.";

/** The name on the desk a block's `graph` setting gives. */
export function graphName(settings: Settings): string {
  const name = settings.one("graph");
  if (!name) throw new Error("this block names no graph: it needs the setting graph");
  return name;
}

/**
 * The graph a block sends: what the first block kept under the block's
 * `graph`. Nothing kept fails the run before anything is sent, with the
 * desk's sentence; a recorded answer needs nothing kept and sends nothing.
 */
export function keptGraph(settings: Settings, ctx: Pick<Context, "source">): Uint8Array {
  const name = graphName(settings);
  const bytes = kept(name);
  if (bytes) return bytes;
  if (ctx.source?.kind === "recorded") return new Uint8Array();
  throw new Error(missing(name));
}

/** The graph each request was made from, and the byte it changed: the request alone holds only the bytes sent. */
const made = new WeakMap<DocumentGraphRequest, { saved: Uint8Array; change: number | null }>();

/** The label of the one box. */
export const CHANGE_BYTE = "Change byte";

/** The one box: Change byte, empty in the lesson. */
export function roundtripPicks(settings: Settings): Box[] {
  const name = settings.one("graph");
  if (name) followCalls(name);
  noteFlips();
  return [{ kind: "line", key: "change", label: CHANGE_BYTE, value: settings.one("change") ?? "", optional: true }];
}

/** The names whose blocks' "Show the call" already follows the desk. */
const followed = new Set<string>();

/**
 * An open "Show the call" of each block that sends what is kept under
 * `name` follows the desk: when the first block keeps a new graph, the
 * panel is filled again, so it lists the new graph in place of the
 * sentence that said none was kept. The block's own listener fills an
 * open panel on its `toggle` event, so that event is sent again.
 */
export function followCalls(name: string): void {
  if (followed.has(name) || typeof document === "undefined") return;
  followed.add(name);
  watchDesk(name, () => {
    for (const block of document.querySelectorAll<HTMLElement>("figure.turbo-block")) {
      if (block.dataset.setGraph !== name) continue;
      const call = block.querySelector<HTMLDetailsElement>(":scope details.turbo-call");
      if (call?.open) call.dispatchEvent(new Event("toggle"));
    }
  });
}

/** Watches the page for a "Show the call" of this block being filled, to add the line that says which bit is flipped. */
let flips: MutationObserver | null = null;

function noteFlips(): void {
  if (flips || typeof MutationObserver === "undefined" || typeof document === "undefined") return;
  flips = new MutationObserver((records) => {
    for (const r of records) for (const added of r.addedNodes) if (added instanceof HTMLElement && added.classList.contains("turbo-call-body")) flipLine(added);
  });
  flips.observe(document.body, { childList: true, subtree: true });
}

/**
 * Under a request of this block that "Show the call" lists, one line
 * when Change byte names a byte: the request holds only the bytes sent,
 * so the line says which bit of which byte the block flipped in them.
 */
function flipLine(body: HTMLElement): void {
  if (body.querySelector("p code")?.textContent !== path(AnalysisService.method.roundTripDocumentGraph).slice(1)) return;
  const block = body.closest<HTMLElement>("figure.turbo-block");
  const saved = kept(block?.dataset.setGraph ?? "");
  const label = [...(block?.querySelectorAll("label") ?? [])].find((l) => l.textContent === CHANGE_BYTE);
  const box = label ? document.getElementById(label.htmlFor) : null;
  if (!saved || !(box instanceof HTMLInputElement)) return;
  let change: number | null;
  try {
    change = changeOf(box.value, saved.length);
  } catch {
    return;
  }
  if (change !== null) body.append(el("p", { class: "tp-call-flip", text: flipSays(change, saved[change]) }));
}

/** The request a block's settings make: the kept graph, with the lowest bit of byte `change` flipped when the box names one. */
export function roundtripRequest(settings: Settings, ctx: Pick<Context, "source">): DocumentGraphRequest {
  const saved = keptGraph(settings, ctx);
  const change = saved.length ? changeOf(settings.one("change"), saved.length) : null;
  const request = create(DocumentGraphRequestSchema, { graph: change === null ? saved : flipped(saved, change) });
  made.set(request, { saved, change });
  return request;
}

/** Each answer's watcher of the desk, by the box it is drawn in: a new answer stops the old one. */
const stale = new WeakMap<HTMLElement, () => void>();

/**
 * Watches the name `drawn` was made from: when the first block keeps a
 * new graph, the answer gets one line over it that says so. The line
 * goes with the block's next run, which draws a new answer.
 */
export function staleWhenKept(box: HTMLElement, name: string, drawn: HTMLElement, saved: Uint8Array): void {
  stale.get(box)?.();
  const warn = (): void => {
    if (!box.contains(drawn) || box.querySelector(":scope > .turbo-stale")) return;
    box.prepend(el("p", { class: "turbo-stale", role: "note", text: STALE }));
  };
  // Each save makes a fresh copy. The first block may have saved a
  // new graph while the call was in flight, before we began watching.
  if (kept(name) !== saved) warn();
  stale.set(box, watchDesk(name, warn));
}

/** The outcome of a refusal: the server's own words, without their code. */
export function refusalOf(e: unknown): string | null {
  if (!(e instanceof ConnectError) || e.code !== Code.InvalidArgument) return null;
  return messageOf(e.rawMessage);
}

/** The run's story, from the request as it was made and what came back. */
function storyOf(request: DocumentGraphRequest, outcome: Omit<Outcome, "change">): Story {
  const own = made.get(request);
  // A recorded answer was made from a graph nobody kept here: the bytes sent are the graph.
  const saved = own?.saved.length ? own.saved : request.graph.length ? request.graph : (outcome.back ?? new Uint8Array());
  return story(saved, { change: own?.change ?? null, ...outcome });
}

export const roundtrip = recipe<DocumentGraphRequest, DocumentGraphResponse>({
  method: AnalysisService.method.roundTripDocumentGraph,
  // Reading a graph back needs no model.
  off: () => "",
  picks: roundtripPicks,
  request: roundtripRequest,
  call: (request, ctx) => ctx.clients.analysis.roundTripDocumentGraph(request, { signal: ctx.signal }),
  draw(box, answer, request) {
    const fig = figure(storyOf(request, { refused: null, back: answer.graph }));
    box.replaceChildren(fig);
  },
  async watch(box, request, settings, ctx) {
    box.replaceChildren(el("p", { class: "turbo-note", text: `Sending ${group(request.graph.length)} bytes to RoundTripDocumentGraph.` }));
    let outcome: Omit<Outcome, "change">;
    try {
      const answer = await ctx.clients.analysis.roundTripDocumentGraph(request, { signal: ctx.signal });
      outcome = { refused: null, back: answer.graph };
    } catch (e) {
      const refused = ctx.signal.aborted ? null : refusalOf(e);
      if (refused === null) {
        box.replaceChildren();
        throw e;
      }
      outcome = { refused, back: null };
    }
    const s = storyOf(request, outcome);
    const fig = figure(s);
    box.replaceChildren(fig);
    staleWhenKept(box, graphName(settings), fig, made.get(request)?.saved ?? request.graph);
    return statusOf(s);
  },
});

/** The figure with its narration, clock and reading line, then the table of the parts and every field of the graph. */
function figure(s: Story): HTMLElement {
  const reduced = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const frames = s.frames;
  const says = el("p", { class: "turbo-says vc-says-now", role: "status" });
  // The narration keeps the room of its longest sentence, so nothing under it moves between frames.
  const sayBox = el("div", { class: "vc-says tp-says" }, [...new Set(frames.map((f) => f.says))].map((t) => el("p", { class: "vc-ghost", "aria-hidden": "true", text: t })), says);
  const pointed = el("p", { class: "turbo-pointed vc-pointed", "aria-live": "polite", text: IDLE });
  const stage = tapeStage(s, reduced);

  const rows = tableRows(s.tape).map((cells) => el("tr", {}, el("th", { scope: "row", class: "tp-name", text: cells[0] }), cells.slice(1).map((c) => el("td", { class: "cell", text: c }))));
  stage.onRead((k, line) => {
    rows.forEach((r, i) => r.classList.toggle("lit", i === k));
    readIn(pointed, line, IDLE);
  });

  let at = -1;
  const ticker = clock(
    frames.length,
    (frame) => {
      // The first frame after Run moves, as does a frame one on from the one shown; any other is shown at once.
      const forward = frame === at + 1;
      at = frame;
      says.textContent = frames[at].says;
      stage.show(at, forward && !reduced);
    },
    { ms: FRAME_MS, times: readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS), label: "The bytes", reduced, autoplay: true },
  );

  const table = el(
    "table",
    { class: "turbo-matrix tp-table" },
    el("caption", { text: "The parts of the graph, one per row." }),
    el("tr", {}, TABLE_HEAD.map((h) => el("th", { scope: "col", text: h }))),
    rows,
  );
  const tableBox = el("div", { class: "turbo-scroll tp-table-box", tabindex: "0", role: "group", "aria-label": "The parts of the graph, one per row" }, table);
  // A tapped row is held, as a part tapped on the strip is.
  rowWalk(tableBox, rows, (k, by) => (by === "tap" ? stage.hold : stage.point)(k === null ? null : { segment: k }));
  const fields = el("details", { class: "tp-fields" }, el("summary", { text: "Every field of the graph" }));
  let filled = false;
  fields.addEventListener("toggle", () => {
    if (!fields.open || filled) return;
    filled = true;
    try {
      fields.append(el("div", { class: "tp-wire" }, wireTree(s.saved)));
    } catch (e) {
      fields.append(el("p", { class: "turbo-error", text: `These bytes could not be read as a graph: ${e instanceof Error ? e.message : String(e)}` }));
    }
  });
  return el("div", { class: "tp-run" }, el("div", { class: "tp-figure turbo-stage" }, sayBox, stage.root, ticker, pointed), tableBox, fields);
}
