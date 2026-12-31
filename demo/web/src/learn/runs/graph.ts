// `turbo run graph`: the lesson's paragraphs through
// `AnalyzeDocumentProgressive` with the profile `default-v1`, and the
// final answer drawn as "the score": the text on top, and one lane per
// layer under a ruler of its bytes, so that marks one above the other
// are at the same place in the text. Pointing at a mark lights what it
// names in the other layers. The graph's bytes are kept on the page's
// desk under the name the block's `save` gives, for the blocks after
// it, and a button saves them as a file. Two tables under the figure
// hold the layers and the items of one lane.

import { create } from "@bufbuild/protobuf";
import { download, el } from "../../dom.js";
import { AnalysisService, AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent, type DocumentGraphResponse } from "../../gen/turbo_analysis_pb.js";
import { OffsetMode } from "../../gen/turbo_typed_annotations_pb.js";
import { firstChosen, IDLE, itemRows, ITEMS_HEAD, laneSays, layerRows, LAYERS_HEAD, NO_ITEMS, notWritten, scoreOf, type Ref, type Score, type ScoreInput } from "../../viz/scorestory.js";
import { analyzed, finalOf, typedOf } from "../analysis.js";
import { clock, readingTimes } from "../clock.js";
import { recipe, type Context, type Settings } from "../contract.js";
import { cutOff, cutPicks, maxTokens, PROFILE } from "../cutdoc.js";
import { keep } from "../desk.js";
import { rowWalk } from "../rowwalk.js";
import { readIn } from "../readbar.js";
import { codeOf, scoreStage } from "../score.js";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 3000;
const MOVE_MS = 700;

/** The settings each request was made from: `save` is no field of the request. */
const made = new WeakMap<AnalyzePipelineRequest, Settings>();

/** The served embedding models, in the server's order. */
function firstModel(ctx: Context): string {
  return (ctx.served?.bundles ?? []).find((b) => b.task === "TASK_EMBED")?.name ?? "";
}

/**
 * The request a block's settings make: each `text` line is one
 * paragraph, joined by an empty line, analysed by `default-v1` on the
 * block's model (else the first embedding model served), with the
 * chunk budget only when the block gives `max-tokens`, and the typed
 * projection asked for on the text as sent, in UTF-8 bytes.
 */
export function graphRequest(settings: Settings, ctx: Context): AnalyzePipelineRequest {
  const paragraphs = settings.all("text");
  if (!paragraphs.length) throw new Error("there is no text to analyze: write one paragraph or more in the box, one per line");
  const budget = settings.one("max-tokens") === undefined ? undefined : { maxTokens: maxTokens(settings) };
  return create(AnalyzePipelineRequestSchema, {
    docId: "lesson",
    text: paragraphs.join("\n\n"),
    profile: PROFILE,
    model: settings.one("model") ?? firstModel(ctx),
    typedResult: { view: 0, offsets: OffsetMode.UTF8 },
    ...(budget ? { chunkBudget: budget } : {}),
  });
}

/** What the story is made from: the final answer, and the text it was asked about. */
export function inputOf(answer: DocumentGraphResponse, sent: string): ScoreInput {
  const typed = answer.typed;
  if (!typed) throw new Error("the answer has no typed projection");
  return {
    text: typed.rawText || sent,
    graphBytes: answer.graph.length,
    layers: answer.layers.map((l) => ({ layer: l.layer, instance: l.instance, status: l.status, annotator: l.annotator, version: l.version, model: l.model?.id ?? "", items: l.items })),
    typed,
  };
}

export const graph = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  off: cutOff,
  picks: cutPicks,
  request(settings, ctx) {
    const request = graphRequest(settings, ctx);
    made.set(request, settings);
    return request;
  },
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer, request) {
    const final = finalOf(answer);
    typedOf(answer);
    const s = scoreOf(inputOf(final, request.text));
    if (!s.lanes.length) throw new Error("The server's answer has no layer.");
    const save = made.get(request)?.one("save");
    // The bytes are kept for the blocks after this one, as a program writes the file its --save names.
    if (save) keep(save, final.graph, request.text);
    const button = save ? el("button", { type: "button", class: "sc-save", text: `Save ${save}` }) : null;
    button?.addEventListener("click", () => download(save!, [final.graph.slice()], "application/octet-stream"));
    box.replaceChildren(el("p", { class: "turbo-note turbo-where", text: s.summary }), figure(s, button));
  },
});

/** The figure with its narration, clock and reading line, the button that saves, then the two tables. */
function figure(s: Score, save: HTMLElement | null): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const frames = s.frames;
  const says = el("p", { class: "turbo-says sc-says-now", role: "status" });
  // The narration keeps the room of its longest sentence, so nothing under it moves between frames.
  const sayBox = el("div", { class: "sc-says" }, [...new Set(frames.map((f) => f.says))].map((t) => el("p", { class: "sc-ghost", "aria-hidden": "true", text: t })), says);
  const pointed = el("p", { class: "turbo-pointed sc-pointed", "aria-live": "polite", text: IDLE });
  const stage = scoreStage(s);

  // The layers, one per row.
  const layerTr = layerRows(s).map((cells, k) => {
    // Names are code; the text itself is words. The cells hold what layerRows says, word for word.
    const from = s.lanes[k].reads.flatMap((r, j) => [j ? ", " : "", r === "turbo:view" ? "the text" : codeOf(r)]);
    return el(
      "tr",
      {},
      el("th", { scope: "row" }, codeOf(cells[0])),
      el("td", {}, codeOf(cells[1])),
      el("td", { class: "cell", text: cells[2] }),
      el("td", {}, cells[3] ? codeOf(cells[3]) : ""),
      el("td", { class: "cell", text: cells[4] }),
      el("td", {}, from),
    );
  });
  const layersTable = el(
    "table",
    { class: "turbo-matrix sc-table sc-layers" },
    el("caption", { text: "The layers, one per row." }),
    el("thead", {}, el("tr", {}, LAYERS_HEAD.map((h) => el("th", { scope: "col", text: h })))),
    el("tbody", {}, layerTr),
  );
  const layersBox = el("div", { class: "turbo-scroll sc-scroll", tabindex: "0", role: "group", "aria-label": "The layers, one per row" }, layersTable);
  const lightRows = (rows: HTMLElement[], k: number | null): void =>
    rows.forEach((r, i) => {
      r.classList.toggle("lit", i === k);
      if (i === k) r.setAttribute("aria-selected", "true");
      else r.removeAttribute("aria-selected");
    });
  function aimLayer(k: number | null): void {
    lightRows(layerTr, k);
    stage.lightLane(k);
    readIn(pointed, k === null ? IDLE : laneSays(s.lanes[k]), IDLE);
  }
  rowWalk(layersBox, layerTr, aimLayer);

  // The items of the chosen lane, one per row.
  let chosen = firstChosen(s);
  let itemTr: HTMLElement[] = [];
  const caption = el("caption");
  const body = el("tbody");
  const itemsTable = el("table", { class: "turbo-matrix sc-table sc-items" }, caption, el("thead", {}, el("tr", {}, ITEMS_HEAD.map((h) => el("th", { scope: "col", text: h })))), body);
  const itemsBox = el("div", { class: "turbo-scroll sc-scroll", tabindex: "0", role: "group" }, itemsTable);
  const walk = rowWalk(itemsBox, [], (k) => stage.point(k === null ? null : { lane: chosen, i: k }));
  const fillItems = (): void => {
    const lane = s.lanes[chosen];
    caption.replaceChildren("The annotations of ", codeOf(lane.id), ", one per row.");
    itemsBox.setAttribute("aria-label", `The annotations of ${lane.id}, one per row`);
    itemTr = itemRows(s, chosen).map((cells) =>
      el("tr", {}, el("th", { scope: "row", text: cells[0] }), el("td", { class: "cell", text: cells[1] }), el("td", { class: "sc-cut", text: cells[2] }), el("td", { text: cells[3] }), el("td", { class: "sc-holds", text: cells[4] })),
    );
    body.replaceChildren(...(itemTr.length ? itemTr : [el("tr", {}, el("td", { colspan: String(ITEMS_HEAD.length), text: lane.status ? notWritten(lane) : NO_ITEMS }))]));
    walk.rows(itemTr);
    stage.chosen(chosen);
  };
  fillItems();
  stage.onChoose((k) => {
    chosen = k;
    fillItems();
    itemsBox.scrollIntoView?.({ block: "nearest" });
  });
  stage.onRead((r: Ref | null, line) => {
    readIn(pointed, line, IDLE);
    lightRows(itemTr, r && r.lane === chosen ? r.i : null);
  });

  let at = -1;
  const ticker = clock(
    frames.length,
    (frame) => {
      // A frame one on from the one shown moves, and so does the first frame when the figure opens on it or
      // starts again from the last (its ruler draws in); any other is shown at once.
      const forward = frame === at + 1 || (frame === 0 && at === frames.length - 1);
      at = frame;
      says.textContent = frames[at].says;
      stage.show(at, forward && !reduced);
    },
    { ms: FRAME_MS, times: readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS), label: "The layers", reduced, autoplay: true },
  );

  const fig = el("div", { class: "sc-figure turbo-stage" }, sayBox, stage.root, ticker, pointed);
  return el("div", { class: "sc-run" }, fig, save ? el("p", { class: "sc-saving" }, save) : null, el("div", { class: "sc-tables" }, layersBox, itemsBox));
}
