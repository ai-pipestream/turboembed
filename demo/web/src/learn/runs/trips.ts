// `turbo run trips`: one sentence sent to several served names again and
// again, a round for each time, and the round trip of every call. The
// figure shows the first round slowly, then all of them on one scale,
// and how often a copy was back before the first one
// (viz/tripstory.ts). What it shows is this browser's round trips and
// not the speed of a model, which is what `turbo-bench` measures.

import { el } from "../../dom.js";
import { GRPCInferenceService, type ModelInferRequest, type ModelInferResponse } from "../../gen/open_inference_grpc_pb.js";
import { code, say } from "../../viz/sentence.js";
import { cells, clocked, HEADINGS, reads, story, type Focus, type TripDoc } from "../../viz/tripstory.js";
import { infer } from "../book.js";
import { recipe, type Context, type Settings } from "../contract.js";
import { copiesOff, copiesPick, devicesOf, namesOf, textsRequest } from "../copies.js";
import { runsOn } from "../devices.js";
import { howOf, narrated } from "../narrated.js";
import { countOf } from "../picks.js";
import { rowWalk } from "../rowwalk.js";
import { trainLanes } from "../trainlanes.js";
import { worded } from "../worded.js";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 4600;
const MOVE_MS = 3200;

/** How many rounds a run has when the block does not say, and the most it may have. */
export const ROUNDS = 20;
export const MOST_ROUNDS = 40;

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a dot to see its round, or at a train to see all of its round trips.";

interface Asked {
  names: string[];
  text: string;
  rounds: number;
}
const asked = new WeakMap<ModelInferRequest, Asked>();
/** The round trips of a run, by its first counted answer: for each name one for each round. */
const came = new WeakMap<ModelInferResponse, number[][]>();

export function askedOf(settings: Settings): Asked {
  const text = (settings.one("text") ?? "").replace(/\s+/g, " ").trim();
  if (!text) throw new Error("there is no sentence: write one in the box");
  const rounds = countOf(settings, "rounds") ?? ROUNDS;
  if (rounds > MOST_ROUNDS) throw new Error(`rounds is ${rounds}, and a run has at most ${MOST_ROUNDS}`);
  return { names: namesOf(settings), text, rounds };
}

/** The order of the names in round `round`: each round starts with the next one, so that none is always first. */
export const turns = (names: readonly string[], round: number): number[] => names.map((_, i) => (i + round) % names.length);

/** Makes the calls, one after another: a call that ran beside another would compete with it for the processor. */
async function trips({ names, text, rounds }: Asked, first: ModelInferRequest, ctx: Context): Promise<{ answer: ModelInferResponse; ms: number[][] }> {
  const requests = names.map((name) => (name === first.modelName ? first : textsRequest(name, [text])));
  // One call that is not counted: a first call may open a connection, or wake a device that sleeps.
  let answer: ModelInferResponse | null = null;
  for (const request of requests) answer = await infer(request, ctx);
  const ms = names.map(() => new Array<number>(rounds).fill(0));
  for (let round = 0; round < rounds; round++) {
    for (const i of turns(names, round)) {
      const got = await infer(requests[i], ctx, (took) => (ms[i][round] = clocked(took)));
      if (i === 0 && round === 0) answer = got;
    }
  }
  if (!answer) throw new Error("there was no call");
  return { answer, ms };
}

export const tripsRun = recipe<ModelInferRequest, ModelInferResponse>({
  method: GRPCInferenceService.method.modelInfer,
  off: copiesOff,
  picks: (settings, ctx) => [...copiesPick(settings, ctx), { kind: "line", key: "text", label: "Sentence", value: settings.one("text") ?? "" }],
  request(settings) {
    const want = askedOf(settings);
    const request = textsRequest(want.names[0], [want.text]);
    asked.set(request, want);
    return request;
  },
  async call(request, ctx) {
    const want = asked.get(request);
    if (!want) throw new Error("the request is not one this block made");
    const { answer, ms } = await trips(want, request, ctx);
    came.set(answer, ms);
    return answer;
  },
  calls(request) {
    const { names = [], rounds = 0 } = asked.get(request) ?? {};
    // One more to each name than there are rounds: the call that is not counted.
    return names.length * (rounds + 1);
  },
  draw(box, answer, request, ctx) {
    const [want, ms] = [asked.get(request), came.get(answer)];
    if (!want || !ms) throw new Error("this answer has no round trips");
    const doc: TripDoc = { copies: want.names.map((name, i) => ({ name, ...runsOn(ctx.served, name), ms: ms[i] })) };
    box.replaceChildren(el("p", { class: "turbo-note turbo-where" }, worded(devicesOf(ctx.served, want.names))), figure(doc));
  },
});

let figures = 0;

/** The figure: the narration, the picture, the clock, the reading line, then the table. */
function figure(doc: TripDoc): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `tr-${++figures}`;
  const { copies } = doc;
  const frames = story(doc);
  const view = trainLanes(doc);

  const rowEls = copies.map((c, i) => el("tr", {}, el("th", { scope: "row" }, el("code", { text: c.name })), cells(doc, i).map((text) => el("td", { class: "cell", text }))));
  const heads = [...HEADINGS.map((h) => el("th", { scope: "col", text: h })), el("th", { scope: "col" }, worded(say`back before ${code(copies[0].name)}`))];
  const table = el("table", { class: "turbo-matrix vt-table tr-table", "aria-labelledby": `${id}-t` }, el("thead", {}, el("tr", {}, heads)), el("tbody", {}, rowEls));
  const tableBox = el("div", { class: "turbo-scroll st-scroll", tabindex: "0", role: "group", "aria-label": "The copies, one per row" }, table);

  const told = narrated<Focus>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "From the first round trip to who was back first",
      idle: IDLE,
      readings: [...copies.map((_, copy) => reads(doc, { copy })), ...copies[0].ms.map((_, round) => reads(doc, { round }))],
      reads: (focus) => reads(doc, focus),
      show: (frame, ms) => view.show(frames[frame], ms),
      light(focus) {
        view.light(focus);
        rowEls.forEach((tr, i) => tr.classList.toggle("lit", focus !== null && "copy" in focus && focus.copy === i));
      },
    },
    reduced,
  );
  view.onPoint((focus, by) => told.point(focus, howOf(by)));
  rowWalk(tableBox, rowEls, (i, by) => told.point(i === null ? null : { copy: i }, howOf(by)));

  return el(
    "div",
    { class: "tr-figure" },
    el("div", { class: "turbo-stage tr-stage" }, told.says, view.root, told.clock, told.line),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id: `${id}-t`, text: `The round trips of ${copies[0].ms.length} rounds, measured in this browser.` }), tableBox),
  );
}
