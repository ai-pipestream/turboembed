// `turbo run tiers`: two sentences sent to several served names, most
// often copies of one model that compute in different types or on
// different devices. The figure shows the angle between each copy's
// vector and the first one's on a pocket watch, with the second
// sentence's for comparison (viz/tierstory.ts); the table has the
// cosines too. How long a copy takes is for `run trips`: one call to
// each says nothing about that.

import { el } from "../../dom.js";
import { GRPCInferenceService, type ModelInferRequest, type ModelInferResponse } from "../../gen/open_inference_grpc_pb.js";
import { cells, groups, HEADINGS, linesOf, reads, story, type Copy, type Focus, type TierDoc } from "../../viz/tierstory.js";
import { vectorsOf } from "../../vectors.js";
import { infer } from "../book.js";
import { recipe, type Settings } from "../contract.js";
import { copiesOff, copiesPick, devicesOf, namesOf, sameBundle, textsRequest } from "../copies.js";
import { runsOn } from "../devices.js";
import { howOf, narrated } from "../narrated.js";
import { rowWalk } from "../rowwalk.js";
import { watchRow } from "../watchrow.js";
import { worded } from "../worded.js";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 4600;
const MOVE_MS = 3000;

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a watch, or at a row, to see the numbers behind it.";

/** What a run was asked besides its first request, and what came back besides its first answer. */
interface Asked {
  names: string[];
  texts: [string, string];
}
const asked = new WeakMap<ModelInferRequest, Asked>();
const came = new WeakMap<ModelInferResponse, ModelInferResponse[]>();

/** One of the two sentences, on one line. */
function sentence(settings: Settings, key: "text" | "other", what: string): string {
  const text = (settings.one(key) ?? "").replace(/\s+/g, " ").trim();
  if (!text) throw new Error(`there is no ${what}: write one in the box`);
  return text;
}

export function askedOf(settings: Settings): Asked {
  return { names: namesOf(settings), texts: [sentence(settings, "text", "first sentence"), sentence(settings, "other", "second sentence")] };
}

export const tiers = recipe<ModelInferRequest, ModelInferResponse>({
  method: GRPCInferenceService.method.modelInfer,
  off: copiesOff,
  picks: (settings, ctx) => [
    ...copiesPick(settings, ctx),
    { kind: "line", key: "text", label: "Sentence", value: settings.one("text") ?? "" },
    { kind: "line", key: "other", label: "Second sentence", value: settings.one("other") ?? "" },
  ],
  request(settings) {
    const want = askedOf(settings);
    const request = textsRequest(want.names[0], want.texts);
    asked.set(request, want);
    return request;
  },
  async call(request, ctx) {
    const want = asked.get(request);
    if (!want) throw new Error("the request is not one this block made");
    const answers: ModelInferResponse[] = [];
    for (const name of want.names) answers.push(await infer(name === request.modelName ? request : textsRequest(name, want.texts), ctx));
    came.set(answers[0], answers);
    return answers[0];
  },
  calls: (request) => asked.get(request)?.names.length ?? 1,
  draw(box, answer, request, ctx) {
    const [want, answers] = [asked.get(request), came.get(answer)];
    if (!want || !answers) throw new Error("this answer has the first copy's vectors alone");
    const copies = want.names.map((name, i): Copy => {
      const [first, second] = vectorsOf(answers[i], 2);
      return { name, ...runsOn(ctx.served, name), vectors: [first, second] };
    });
    const other = copies.find((c) => c.vectors[0].length !== copies[0].vectors[0].length);
    if (other) throw new Error(`${copies[0].name} answers with ${copies[0].vectors[0].length} numbers and ${other.name} with ${other.vectors[0].length}, so their vectors cannot be compared`);
    const doc: TierDoc = { texts: want.texts, copies, same: sameBundle(ctx.served, want.names) };
    box.replaceChildren(el("p", { class: "turbo-note turbo-where" }, worded(devicesOf(ctx.served, want.names))), figure(doc));
  },
});

let figures = 0;

/** The figure: the narration, the picture, the clock, the reading line, then the table. */
function figure(doc: TierDoc): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `tw-${++figures}`;
  const frames = story(doc);
  const lines = linesOf(doc);
  const view = watchRow(doc);
  const n = doc.copies.length;

  const rowEls = lines.map((l) => el("tr", {}, el("th", { scope: "row" }, el("code", { text: doc.copies[l.copy].name })), cells(l).map((text) => el("td", { class: "cell", text }))));
  const heads = groups(doc).map((head) => el("tr", { class: "tw-group" }, el("th", { scope: "rowgroup", colspan: String(HEADINGS.length) }, worded(head))));
  const table = el(
    "table",
    { class: "turbo-matrix vt-table tw-table", "aria-labelledby": `${id}-t` },
    el("thead", {}, el("tr", {}, HEADINGS.map((h) => el("th", { scope: "col", text: h })))),
    el("tbody", {}, heads[0], rowEls.slice(0, n)),
    el("tbody", {}, heads[1], rowEls.slice(n)),
  );
  const tableBox = el("div", { class: "turbo-scroll st-scroll", tabindex: "0", role: "group", "aria-label": "The copies, one per row" }, table);

  const told = narrated<Focus>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "From the first vector to the second sentence",
      idle: IDLE,
      readings: lines.map((l) => reads(doc, l)),
      reads: (focus) => reads(doc, focus),
      show: (frame, ms) => view.show(frames[frame], ms),
      light(focus) {
        // The second sentence has one watch, the first copy's.
        view.light(focus?.second ? { copy: 0, second: true } : focus);
        rowEls.forEach((tr, i) => tr.classList.toggle("lit", focus !== null && lines[i].copy === focus.copy && lines[i].second === focus.second));
      },
    },
    reduced,
  );
  view.onPoint((focus, by) => told.point(focus, howOf(by)));
  rowWalk(tableBox, rowEls, (i, by) => told.point(i === null ? null : { copy: lines[i].copy, second: lines[i].second }, howOf(by)));

  return el(
    "div",
    { class: "tw-figure" },
    el("div", { class: "turbo-stage tw-stage" }, told.says, view.root, told.clock, told.line),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id: `${id}-t`, text: "How far apart the vectors are." }), tableBox),
  );
}
