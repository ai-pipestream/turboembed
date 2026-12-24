// `turbo run values`: one analysis that finds every number, amount of
// money, quantity, date and time in a text, and the date of the text
// itself. It plays as "the ledger": the notice with each value marked
// by its kind, each lifting into a row beside its value, one kind at a
// time. Two tables hold every mention and every annotation.

import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService, AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { OffsetMode } from "../../gen/turbo_typed_annotations_pb.js";
import {
  IDLE,
  KIND_NAMES,
  KINDS,
  kindsOf,
  mentionReads,
  mentionRow,
  mentionsCaption,
  mentionsOf,
  annotationRows,
  annotationsCaption,
  story,
  summaryLine,
  valueDoc,
  type Mention,
  type ValueDoc,
} from "../../viz/valuestory.js";
import { analyzed, typedOf } from "../analysis.js";
import { clock, readingTimes } from "../clock.js";
import { recipe, type Pick, type Settings } from "../contract.js";
import { ledger, sample, STAGGER_MS, TRAVEL_MS, type How } from "../ledger.js";
import { rowWalk, type By } from "../rowwalk.js";
import { keepInSight } from "../readbar.js";
import { textOf } from "../viewdoc.js";

/** The six steps, in the order they are sent. None needs a model. */
export const STEPS = ["turbo-numeric:numbers", "turbo-numeric:money", "turbo-numeric:quantities", "turbo-numeric:temporal", "turbo-numeric:document-date", "turbo-grammar:times"] as const;

/** How long a frame stays while the figure plays, and how long its rows take to arrive. */
const FRAME_MS = 3200;
const MOVE_MS = TRAVEL_MS + 6 * STAGGER_MS;

/** The order of the parts of the figure, top to bottom, by their classes. */
export const ORDER = ["vt-says-box", "vl-stage", "turbo-clock", "vl-legend", "vt-reads-box"] as const;

/** The reader's box of text. */
export function valuesPick(settings: Settings): Pick {
  return { kind: "lines", key: "text", label: "The text", values: settings.all("text"), whole: true };
}

/** The request of `run values`: the text, the six steps, and the typed answer on the text as sent, in UTF-8 bytes. */
export function valuesRequest(settings: Settings): AnalyzePipelineRequest {
  return create(AnalyzePipelineRequestSchema, {
    docId: "lesson",
    text: textOf(settings),
    steps: [...STEPS],
    typedResult: { view: 0, offsets: OffsetMode.UTF8 },
  });
}

let figures = 0;

export const values = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  // The value steps need no model.
  off: () => "",
  picks: (settings) => [valuesPick(settings)],
  request: (settings) => valuesRequest(settings),
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer) {
    const doc = valueDoc(typedOf(answer));
    const mentions = mentionsOf(doc);
    const note = el("p", { class: "turbo-note turbo-where", text: summaryLine(doc, mentions) });
    box.replaceChildren(note, figure(doc, mentions));
  },
});

/** The figure: the narration, the stage, the clock, the legend, the reading line, then the tables. */
function figure(doc: ValueDoc, mentions: Mention[]): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const frames = story(doc);
  const stage = ledger(doc, mentions);

  // The narration keeps the room of its longest sentence, the reading line the room of its longest line.
  const says = el("p", { class: "turbo-says vt-says", role: "status" });
  const saysBox = el("div", { class: "vt-says-box vl-says-box" }, says, el("div", { class: "vt-room", "aria-hidden": "true" }, frames.map((f) => el("p", { class: "turbo-says", text: f.says }))));
  const line = el("p", { class: "turbo-pointed vt-reads", "aria-live": "polite" });
  const longest = [IDLE, ...mentions.map(mentionReads)].reduce((a, b) => (b.length > a.length ? b : a));
  const lineBox = el("div", { class: "vt-reads-box" }, line, el("p", { class: "turbo-pointed vt-room", "aria-hidden": "true", text: longest }));

  // The legend: the kinds the answer holds, each with a sample of its underline.
  // A number inside a mention of another kind has its mark in the second frame, so the key names numbers whenever there are any.
  const kinds = KINDS.filter((k) => kindsOf(mentions).includes(k) || (k === "number" && doc.annotations.some((r) => r.value.case === "number")));
  const legend = kinds.length ? el("p", { class: "turbo-legend vl-legend" }, kinds.map((k) => el("span", { class: "vl-key" }, sample(k), KIND_NAMES[k]))) : null;

  // The tables.
  const id = `vl-t-${++figures}`;
  const mentionRows: HTMLElement[] = [];
  const mentionTable = el(
    "table",
    { class: "turbo-matrix vt-table vl-table", "aria-labelledby": `${id}-mentions` },
    el("thead", {}, el("tr", {}, ["#", "bytes", "as written", "number", "money", "quantity", "date", "time"].map((h) => el("th", { scope: "col", text: h })))),
    el(
      "tbody",
      {},
      mentions.map((m) => {
        const c = mentionRow(m);
        const tr = el(
          "tr",
          {},
          el("th", { scope: "row", class: "num", text: String(c.n) }),
          el("td", { class: "num", text: c.bytes }),
          el("td", { class: "vl-written" }, el("span", { class: `vl-wrote-cell vl-k-${m.kind}`, title: KIND_NAMES[m.kind], text: c.written })),
          ...[c.number, c.money, c.quantity, c.date, c.time].map((v) => el("td", { class: "vl-v", text: v })),
        );
        mentionRows.push(tr);
        return tr;
      }),
    ),
  );
  const annotations = annotationRows(doc, mentions);
  const annotationEls: HTMLElement[] = [];
  const annotationTable = el(
    "table",
    { class: "turbo-matrix vt-table vl-table", "aria-labelledby": `${id}-annotations` },
    el("thead", {}, el("tr", {}, ["layer", "bytes", "as written", "fields"].map((h) => el("th", { scope: "col", text: h })))),
    el(
      "tbody",
      {},
      annotations.map((r) => {
        const tr = el("tr", {}, el("th", { scope: "row" }, el("code", { text: r.layer })), el("td", { class: "num", text: r.bytes }), el("td", { class: "vl-written", text: r.written }), el("td", { class: "vl-fields" }, el("code", { text: r.fields })));
        annotationEls.push(tr);
        return tr;
      }),
    ),
  );
  const mentionsBox = mentions.length ? el("div", { class: "turbo-scroll vl-scroll", tabindex: "0", role: "group", "aria-label": "The mentions, one per row" }, mentionTable) : null;
  const annotationsBox = annotations.length ? el("div", { class: "turbo-scroll vl-scroll", tabindex: "0", role: "group", "aria-label": "The annotations, one per row" }, annotationTable) : null;
  const tables = el(
    "div",
    { class: "vt-tables" },
    el("p", { class: "vt-caption", id: `${id}-mentions`, text: mentionsCaption(doc, mentions) }),
    mentionsBox,
    el("p", { class: "vt-caption", id: `${id}-annotations`, text: annotationsCaption(doc) }),
    annotationsBox,
  );
  // A row walked to is read as one under the mouse is; a tapped one is picked, as a click in the picture picks.
  const how = (by: By): How => (by === "tap" ? "pick" : "hover");
  if (mentionsBox) rowWalk(mentionsBox, mentionRows, (i, by) => point(i, how(by)));
  if (annotationsBox) rowWalk(annotationsBox, annotationEls, (i, by) => pointAnnotation(i, how(by)));

  // What is lit: what the pointer is over, else what the reader chose, else what the frame lights.
  let at = 0;
  let picked: number | null = null;
  let hovered: number | null = null;
  /** The row of the annotations table the pointer or the walk is on: it has a mark of its own over the light of its mention's rows. */
  let cursor: number | null = null;
  const render = (): void => {
    const focus = hovered ?? picked;
    stage.light(focus !== null ? [focus] : frames[at].lit);
    says.textContent = frames[at].says;
    line.textContent = focus !== null ? mentionReads(mentions[focus]) : IDLE;
    keepInSight(line, focus !== null);
    mentionRows.forEach((tr, k) => tr.classList.toggle("lit", focus === k));
    annotationEls.forEach((tr, k) => {
      const mention = annotations[k].mention;
      const here = k === cursor && (mention < 0 || mention === focus);
      tr.classList.toggle("vl-kin", focus !== null && mention === focus);
      tr.classList.toggle("lit", here);
      if (here) tr.setAttribute("aria-selected", "true");
      else tr.removeAttribute("aria-selected");
    });
  };

  let first = true;
  const ticker = clock(
    frames.length,
    (frame) => {
      // A step forward moves; a step back, or a jump, puts the frame in place at once.
      const forward = frame === at + 1;
      at = frame;
      picked = null;
      stage.show(frames[frame], first || reduced || !forward ? 0 : MOVE_MS);
      first = false;
      render();
    },
    { ms: FRAME_MS, times: readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS, 0), label: "Finding the values", reduced, autoplay: true },
  );
  const play = ticker.querySelector<HTMLButtonElement>(".turbo-play");
  play?.addEventListener("click", () => {
    if (play.textContent === "Pause") {
      picked = null;
      render();
    }
  });

  function point(k: number | null, how: How): void {
    if (how === "hover") hovered = k;
    else {
      picked = k;
      hovered = null;
      // A mention the reader chooses holds the story where it is.
      if (k !== null && play?.textContent === "Pause") play.click();
    }
    render();
  }
  stage.onPoint(point);

  /** Pointing at an annotation's row, walking to it or tapping it: the row is the cursor, and its mention is read. */
  function pointAnnotation(i: number | null, how: How): void {
    cursor = i;
    point(i === null || annotations[i].mention < 0 ? null : annotations[i].mention, how);
  }

  const parts: Record<(typeof ORDER)[number], HTMLElement | null> = { "vt-says-box": saysBox, "vl-stage": stage.root, "turbo-clock": ticker, "vl-legend": legend, "vt-reads-box": lineBox };
  return el("div", { class: "vl-figure" }, el("div", { class: "turbo-stage vl-box" }, ORDER.map((part) => parts[part])), tables);
}
