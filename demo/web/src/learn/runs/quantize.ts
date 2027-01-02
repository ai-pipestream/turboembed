// `turbo run quantize`: one text's vector as float32 values, int8 codes
// and bits. The ranges of int8 are calibrated on sentences of a sample
// text, as in `run recall` (learn/book.ts). The figure follows one
// dimension from its value to its code and back, then has the reader
// look at any of them.

import { el } from "../../dom.js";
import { GRPCInferenceService, type ModelInferRequest, type ModelInferResponse } from "../../gen/open_inference_grpc_pb.js";
import { dimensionReads, dimensions, f4, HEADINGS, PARTS, quantNote, quantRow, quantStory, tableSays, type Dimension, type Part, type QuantDoc } from "../../viz/quantstory.js";
import { oneLine } from "../../viz/recallstory.js";
import { plain } from "../../viz/sentence.js";
import { bookOff, bookPicks, calibrateOf, calibrationOf, formsOf, formsRequest, infer, known, models, sentencesOf, type Calibration } from "../book.js";
import { recipe, type Settings } from "../contract.js";
import { where } from "../devices.js";
import { howOf, narrated } from "../narrated.js";
import { quantView } from "../quantview.js";
import { rowWalk } from "../rowwalk.js";
import { loadSample, sampleFile, sampleTitle } from "../sampletexts.js";
import { modelIn } from "../modelpick.js";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 4200;
const MOVE_MS = 1700;

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a column of the strips, or walk them with the arrow keys, to see any other dimension.";

/** What a run was asked besides the texts its request has. */
interface Asked {
  file: string;
  calibrate: number;
  text: string;
}

const asked = new WeakMap<ModelInferRequest, Asked>();
const came = new WeakMap<ModelInferResponse, Calibration>();

/** What the settings ask for, or why they cannot be run. */
export function textOf(settings: Settings): Asked {
  const text = oneLine(settings.one("text") ?? "");
  if (!text) throw new Error("there is no text: write one in the box");
  return { file: sampleFile(settings), calibrate: calibrateOf(settings), text };
}

export const quantize = recipe<ModelInferRequest, ModelInferResponse>({
  method: GRPCInferenceService.method.modelInfer,
  off: bookOff,
  ready: (settings) => loadSample(sampleFile(settings)),
  picks: (settings, ctx) => [...bookPicks(settings, ctx), { kind: "line", key: "text", label: "The query", value: settings.one("text") ?? "" }],
  // The ranges come from the server, so before the first run the request has none.
  request(settings, ctx) {
    const want = textOf(settings);
    const model = modelIn(settings, models(ctx));
    const request = formsRequest(model, [want.text], known(want.file, model, want.calibrate).calibration?.ranges);
    asked.set(request, want);
    return request;
  },
  async call(request, ctx) {
    const want = asked.get(request);
    if (!want) throw new Error("the request is not one this block made");
    await sentencesOf(want.file, ctx);
    const calibration = await calibrationOf(want.file, request.modelName, want.calibrate, ctx);
    // The request that "Show the call" has is the one that is sent.
    request.inputs = formsRequest(request.modelName, [want.text], calibration.ranges).inputs;
    const answer = await infer(request, ctx);
    came.set(answer, calibration);
    return answer;
  },
  draw(box, answer, request, ctx) {
    const [want, calibration] = [asked.get(request), came.get(answer)];
    if (!want || !calibration) throw new Error("this answer came without the ranges its codes were made with");
    const forms = formsOf(answer, 1);
    const doc: QuantDoc = { text: want.text, values: forms.float32[0], codes: forms.int8[0], bits: forms.binary[0], ranges: calibration.ranges, samples: calibration.vectors };
    box.replaceChildren(el("p", { class: "turbo-note turbo-where", text: quantNote(doc, request.modelName, where(ctx.served, request.modelName), sampleTitle(want.file)) + (Number(answer.parameters.truncated_rows?.parameterChoice.value ?? 0) > 0 ? " The model cut the text to its token limit." : "") }), figure(doc));
  },
});

/** The four numbers of a dimension under the ruler: a form's name, its size, its mark on the ruler, and from which part of the story on it has its number. */
const CHIPS: { name: string; size: string; mark?: string; from: Part; value(d: Dimension): string; note(d: Dimension): string }[] = [
  { name: "float32", size: "4 bytes", mark: "qz-is-value", from: "vector", value: (d) => f4(d.value), note: () => "" },
  { name: "int8", size: "1 byte", from: "code", value: (d) => String(d.code), note: (d) => (d.side === "inside" ? "" : `${d.side} its range`) },
  { name: "read back", size: "", mark: "qz-is-back", from: "back", value: (d) => f4(d.back), note: (d) => `off by ${f4(d.off)}` },
  { name: "binary", size: "1 bit", from: "bits", value: (d) => String(d.bit), note: () => "" },
];

/** The share of a move after which the ruler has the frame's dimension and its number. */
const ARRIVES = 0.6;

let figures = 0;

/** The figure: the narration, the strips over the ruler of one dimension, that dimension's numbers, the clock and the reading line, then the table. */
function figure(doc: QuantDoc): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `qz-${++figures}`;
  const dims = dimensions(doc);
  const frames = quantStory(doc, dims);
  const view = quantView(doc, dims, (d) => plain(dimensionReads(dims[d])));

  const chips = CHIPS.map((c) => {
    const [value, note] = [el("span", { class: "qz-number" }), el("span", { class: "qz-note" })];
    return { ...c, value: value, of: c.value, note, noteOf: c.note, root: el("div", { class: "qz-chip" }, el("span", { class: "qz-chip-name" }, c.mark ? el("i", { class: c.mark, "aria-hidden": "true" }) : "", c.name, c.size ? el("small", { text: ` ${c.size}` }) : ""), value, note) };
  });
  const fill = (dim: number, part: Part): void => {
    for (const c of chips) {
      const has = PARTS.indexOf(part) >= PARTS.indexOf(c.from);
      c.root.classList.toggle("on", has);
      c.value.textContent = has ? c.of(dims[dim]) : "";
      c.note.textContent = has ? c.noteOf(dims[dim]) : "";
    }
  };

  const mark = (d: Dimension): string => (d.side === "above" ? " ▲" : d.side === "below" ? " ▼" : "");
  const rowEls = dims.map((d) => {
    const [name, value, ...rest] = quantRow(d);
    return el("tr", { class: mark(d) ? "qz-past" : undefined }, el("th", { scope: "row", class: "num", text: name }), el("td", { class: "num", text: value + mark(d) }), rest.map((v) => el("td", { class: "num", text: v })));
  });
  const table = el("table", { class: "turbo-matrix rc-table qz-table", "aria-labelledby": `${id}-t` }, el("thead", {}, el("tr", {}, HEADINGS.map((h) => el("th", { scope: "col", text: h })))), el("tbody", {}, rowEls));
  const tableBox = el("div", { class: "turbo-scroll qz-scroll", tabindex: "0", role: "group", "aria-label": "The dimensions, one per row" }, table);

  let [move, coming] = [0, 0];
  const told = narrated<number>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "Quantizing a vector",
      idle: IDLE,
      readings: dims.map(dimensionReads),
      reads: (dim) => dimensionReads(dims[dim]),
      show(frame, ms) {
        move = ms;
        view.show(frames[frame], ms);
      },
      light(dim, frame) {
        const shown = view.point(dim);
        clearTimeout(coming);
        // The numbers come when the move has come to them.
        if (move > 0 && dim === null) coming = window.setTimeout(() => fill(shown, frames[frame].part), move * ARRIVES);
        else fill(shown, frames[frame].part);
        move = 0;
        rowEls.forEach((tr, i) => tr.classList.toggle("lit", i === dim));
      },
    },
    reduced,
  );
  view.onPoint((dim, by) => told.point(dim, howOf(by)));
  rowWalk(tableBox, rowEls, (i, by) => told.point(i, howOf(by)));

  return el(
    "div",
    { class: "rc-figure" },
    el("div", { class: "turbo-stage qz-stage" }, told.says, view.root, el("div", { class: "qz-chips" }, chips.map((c) => c.root)), told.clock, told.line),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id: `${id}-t`, text: tableSays(dims) }), tableBox),
  );
}
