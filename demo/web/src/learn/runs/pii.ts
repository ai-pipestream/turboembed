// `turbo run pii`: one analysis that finds the PII of a text and scores
// it. With a `mask` the same analysis also replaces what it found, and a
// second one scores the text that came out of it. The figure plays both;
// the table has a row for each kind, or for each place that was replaced.

import { Code, ConnectError } from "@connectrpc/connect";
import { el } from "../../dom.js";
import { AnalysisService, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { cells, foundReads, HEADINGS, MASK_HEADINGS, maskCells, maskFoot, MASKS, points, readings, rowReads, rowsOf, scoreReads, story, type Focus, type Mask, type PiiDoc } from "../../viz/piistory.js";
import { analyzed, typedOf } from "../analysis.js";
import { recipe, type Pick, type Settings } from "../contract.js";
import { howOf, narrated } from "../narrated.js";
import { editsOf, findingsOf, piiRequest, riskOf, sourceOf } from "../piidoc.js";
import { piiText } from "../piitext.js";
import { rowWalk } from "../rowwalk.js";
import { textOf } from "../viewdoc.js";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 4400;
const MOVE_MS = 2600;

/** The longest text the picture draws, in characters, and the most pieces of PII in it. */
export const MOST_CHARS = 900;
export const MOST_PIECES = 24;

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a piece of PII, or at a row, to see how the server knows it.";

const NAMES: Record<Mask, string> = { off: "Nothing", stars: "Stars", "last-four": "Stars, but a card keeps its last four digits", placeholders: "Placeholders" };

/** What a block's settings put in the place of the PII; nothing when they leave it out. */
export function maskOf(settings: Settings): Mask {
  const mask = settings.one("mask") ?? "off";
  const known = MASKS.find((m) => m === mask);
  if (!known) throw new Error(`mask is ${mask}, and it must be one of ${MASKS.join(", ")}`);
  return known;
}

/** A server may be started so that it sends no rewritten text back. Its message names a field of the call, so the reader gets the option to start it with instead. */
export function refusal(e: unknown): unknown {
  if (!(e instanceof ConnectError) || e.code !== Code.FailedPrecondition || !e.rawMessage.includes("pii_output.rewritten_text")) return e;
  return new ConnectError("this server does not send masked text back. Start it with --pii-output-allow rewritten-text, and run this again", e.code);
}

/** What a run replaces the PII with, by its request, and what the server finds in the new text, by the first answer. */
const masks = new WeakMap<AnalyzePipelineRequest, Mask>();
const again = new WeakMap<AnalyzeProgressiveEvent, AnalyzeProgressiveEvent>();

export const pii = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  // Older servers omit this limit. Keep handling a refusal at call time too.
  off: (settings, ctx) => ctx.served?.piiRewrittenTextAllowed === false && maskOf(settings) !== "off"
    ? "This server cannot return masked text. On your own workbench use --pii-output-allow rewritten-text."
    : "",
  picks: (settings, ctx): Pick[] => [
    { kind: "lines", key: "text", label: "The text", values: settings.all("text"), whole: true },
    { kind: "choice", key: "mask", label: "Replace the PII with", options: MASKS.filter((value) => value === "off" || ctx.served?.piiRewrittenTextAllowed !== false).map((value) => ({ value, label: NAMES[value] })), now: maskOf(settings) },
  ],
  request(settings) {
    const [text, mask] = [textOf(settings), maskOf(settings)];
    const size = [...text].length;
    if (size > MOST_CHARS) throw new Error(`the text has ${size} characters, and this block draws at most ${MOST_CHARS}`);
    const request = piiRequest(text, { score: true, mask });
    masks.set(request, mask);
    return request;
  },
  async call(request, ctx) {
    const answer = await analyzed(request, ctx).catch((e: unknown) => {
      throw refusal(e);
    });
    if (masks.get(request) !== "off") again.set(answer, await analyzed(piiRequest(typedOf(answer).rawText || request.text, { score: true }), ctx));
    return answer;
  },
  draw(box, answer, request) {
    const doc = docOf(answer, request);
    if (doc.found.length > MOST_PIECES) throw new Error(`the server finds ${doc.found.length} pieces of PII, and this block draws at most ${MOST_PIECES}`);
    box.replaceChildren(figure(doc));
  },
});

/** One run's answers, as the figure draws them. */
function docOf(answer: AnalyzeProgressiveEvent, request: AnalyzePipelineRequest): PiiDoc {
  const { text } = request;
  const typed = typedOf(answer);
  const [found, risk, mask, second] = [findingsOf(typed), riskOf(typed), masks.get(request) ?? "off", again.get(answer)];
  if (mask === "off" || !second) return { text, found, risk };
  const edits = editsOf(typed, text);
  // The findings have their places in the new text; the edits know where they were.
  const places = found.map(({ kind, tier, start, end, label }, i) => {
    const edit = edits.find((e) => e.found.includes(i));
    const words = label && { label: { start: sourceOf(edits, label.start), end: sourceOf(edits, label.end) } };
    return { kind, tier, start: edit?.start ?? start, end: edit?.end ?? end, ...words };
  });
  // A text with nothing in it to replace comes back as no text at all.
  return { text, found: places, risk, masked: { mask, text: typed.rawText || text, edits, risk: riskOf(typedOf(second)) } };
}

let figures = 0;

/** The figure: the narration, the picture, the clock, the reading line, then the table. */
function figure(doc: PiiDoc): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `pi-${++figures}`;
  const frames = story(doc);
  const view = piiText(doc);
  const rows = rowsOf(doc);
  const { masked } = doc;

  // One row for each kind, or, when the text was rewritten, one for each place.
  const line = ([first, kind, ...rest]: string[]) => el("tr", {}, el("th", { scope: "row", text: first }), el("td", {}, el("code", { text: kind })), rest.map((text) => el("td", { text })));
  const rowEls = masked ? masked.edits.map((e) => line(maskCells(doc, e))) : rows.map((r) => line(cells(doc, r)));
  const heads = masked ? MASK_HEADINGS : HEADINGS;
  const [level, score] = masked ? maskFoot(doc, masked.risk) : [doc.risk.level, points(doc.risk.score)];
  const foot = !rows.length ? null : el("tfoot", {}, el("tr", {}, el("th", { scope: "row", text: "score" }), el("td", { colspan: String(heads.length - 2), text: level }), el("td", { text: score })));
  const table = el("table", { class: `turbo-matrix vt-table pi-table${masked ? " pi-becomes" : ""}`, "aria-labelledby": `${id}-t` }, el("thead", {}, el("tr", {}, heads.map((h) => el("th", { scope: "col", text: h })))), el("tbody", {}, rowEls), foot);
  const tableBox = el("div", { class: "turbo-scroll st-scroll", tabindex: "0", role: "group", "aria-label": masked ? "The places, one per row" : "The kinds, one per row" }, table);

  const told = narrated<Focus>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: masked ? "From the text to its masked copy" : "From the text to its score",
      idle: doc.found.length ? IDLE : "",
      readings: readings(doc),
      reads: (focus) => ("piece" in focus ? foundReads(doc, focus.piece) : rows[focus.row] ? rowReads(doc, rows[focus.row]) : scoreReads(doc)),
      show: (frame, ms) => view.show(frames[frame], ms),
      light(focus) {
        view.light(focus);
        const its = focus === null ? [] : "piece" in focus ? [focus.piece] : (rows[focus.row]?.found ?? []);
        const has = (k: number): boolean => (masked ? masked.edits[k].found : rows[k].found).some((i) => its.includes(i));
        rowEls.forEach((tr, k) => tr.classList.toggle("lit", has(k)));
      },
    },
    reduced,
  );
  view.onPoint((focus, by) => told.point(focus, howOf(by)));
  rowWalk(tableBox, rowEls, (i, by) => told.point(i === null ? null : masked ? { piece: masked.edits[i].found[0] } : { row: i }, howOf(by)));

  return el(
    "div",
    { class: "pi-figure" },
    el("div", { class: "turbo-stage pi-stage" }, told.says, view.root, told.clock, told.line),
    rowEls.length ? el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id: `${id}-t`, text: masked ? "What the server found, and what stands there now." : "Each kind, how the server knows it, and its points." }), tableBox) : null,
  );
}
