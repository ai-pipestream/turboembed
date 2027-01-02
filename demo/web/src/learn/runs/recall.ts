// `turbo run recall`: a whole sample text searched four times. The page
// has the server split the text into sentences, calibrates int8 on some
// of them, and asks for the vectors of every sentence and every query,
// each as float32, int8 and binary from one run of the model
// (learn/book.ts). Then it searches with each form and counts how many
// of the ten nearest by float32 the smaller vectors still find. The
// index is drawn as a cat that loses its squares as the index loses its
// bytes.

import { el } from "../../dom.js";
import type { ModelInferRequest, ModelInferResponse } from "../../gen/open_inference_grpc_pb.js";
import { GRPCInferenceService } from "../../gen/open_inference_grpc_pb.js";
import { board, colouredAt, hitsAt, nearestRows, note, oneLine, orderAt, readsAt, recallRows, saysAt, saysLater, SCORED, searchesOf, squaresOf, start, STEPS, topOf, type RecallDoc, type Search } from "../../viz/recallstory.js";
import { placesIn, type Forms } from "../../viz/codes.js";
import { grouped } from "../../viz/scorestory.js";
import { batches, bookOff, bookPicks, calibrateOf, calibrationOf, formsOf, formsRequest, infer, known, models, sentencesOf, textsPerCall, type Calibration } from "../book.js";
import { catView } from "../catview.js";
import { recipe, type Settings } from "../contract.js";
import { where } from "../devices.js";
import { hitList, placeMark } from "../hitlist.js";
import { howOf, narrated } from "../narrated.js";
import { PLACES, placeGrid } from "../placegrid.js";
import { countOf } from "../picks.js";
import { rowWalk } from "../rowwalk.js";
import { loadSample, sampleFile, sampleTitle } from "../sampletexts.js";
import { searchTabs } from "../searchtabs.js";
import { modelIn } from "../modelpick.js";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 4200;
const MOVE_MS = 1500;

/** The most queries a run takes: each is a row of a table and a choice in the picture. */
export const MOST_QUERIES = 20;

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a sentence, or walk the list with the arrow keys, to see its place in each search.";

/** What a run was asked besides the texts its request has. */
interface Asked {
  file: string;
  calibrate: number;
  candidates: number;
  queries: string[];
}

/** What a run came back with besides its first answer. */
interface Came {
  sentences: string[];
  calibration: Calibration;
  forms: Forms;
  truncated: boolean;
}

const asked = new WeakMap<ModelInferRequest, Asked>();
const came = new WeakMap<ModelInferResponse, Came>();

/** What the settings ask for, or why they cannot be run. */
export function askedOf(settings: Settings): Asked {
  const queries = settings.all("query").map(oneLine);
  if (!queries.length) throw new Error("there is no query: write one or more in the box");
  if (queries.length > MOST_QUERIES) throw new Error(`there are ${queries.length} queries, and a run takes at most ${MOST_QUERIES}`);
  return { file: sampleFile(settings), calibrate: calibrateOf(settings), candidates: countOf(settings, "candidates") ?? 40, queries };
}

/** The merged forms of the answers to several calls, in the order of their texts. */
const joined = (parts: readonly Forms[]): Forms => ({ float32: parts.flatMap((p) => p.float32), int8: parts.flatMap((p) => p.int8), binary: parts.flatMap((p) => p.binary) });

export const recall = recipe<ModelInferRequest, ModelInferResponse>({
  method: GRPCInferenceService.method.modelInfer,
  off: bookOff,
  lead: true,
  ready: (settings) => loadSample(sampleFile(settings)),
  picks: (settings, ctx) => [...bookPicks(settings, ctx), { kind: "lines", key: "query", label: "The queries, one per line", values: settings.all("query") }],
  // The sentences and the ranges come from the server, so before the first run the request has the queries alone.
  request(settings, ctx) {
    const want = askedOf(settings);
    const model = modelIn(settings, models(ctx));
    const before = known(want.file, model, want.calibrate);
    const request = formsRequest(model, [...want.queries, ...(before.sentences ?? [])].slice(0, before.perCall), before.calibration?.ranges);
    asked.set(request, want);
    return request;
  },
  async call(request, ctx) {
    const want = asked.get(request);
    if (!want) throw new Error("the request is not one this block made");
    const sentences = await sentencesOf(want.file, ctx);
    const calibration = await calibrationOf(want.file, request.modelName, want.calibrate, ctx);
    const parts = batches([...want.queries, ...sentences], await textsPerCall(request.modelName, ctx));
    const requests = parts.map((texts) => formsRequest(request.modelName, texts, calibration.ranges));
    // The request that "Show the call" has is the first one that is sent.
    request.inputs = requests[0].inputs;
    // One call after another: a server has few sessions of a model, and this run holds one of them at a time.
    const answers: ModelInferResponse[] = [];
    for (const r of [request, ...requests.slice(1)]) answers.push(await infer(r, ctx));
    const truncated = answers.some((a) => Number(a.parameters.truncated_rows?.parameterChoice.value ?? 0) > 0);
    came.set(answers[0], { sentences, calibration, truncated, forms: joined(answers.map((a, i) => formsOf(a, parts[i].length))) });
    return answers[0];
  },
  draw(box, answer, request, ctx) {
    const [want, got] = [asked.get(request), came.get(answer)];
    if (!want || !got) throw new Error("this answer has the first call's vectors alone");
    const doc: RecallDoc = {
      title: sampleTitle(want.file),
      sentences: got.sentences,
      dim: got.forms.float32[0].length,
      calibrated: got.calibration.at.length,
      searches: searchesOf(want.queries, got.sentences.length, got.forms, got.calibration.ranges),
    };
    box.replaceChildren(el("p", { class: "turbo-note turbo-where", text: note(doc, request.modelName, where(ctx.served, request.modelName)) + (got.truncated ? " Some sentences or queries were cut to the model's token limit. The search compares only the parts that fit." : "") }), figure(doc, want.candidates));
  },
});

let figures = 0;

/** The figure: the narration, the query, the tabs, the cat on the list of results, the grid of places, the clock, the legend and the reading line, then the tables. */
function figure(doc: RecallDoc, candidates: number): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `rc-${++figures}`;
  const n = doc.sentences.length;
  const top = topOf(doc);
  const squares = squaresOf(doc);
  // The candidates come in tens, from the ten a search answers with to the hundred places the grid has.
  const most = Math.min(PLACES, n);
  let taken = Math.min(most, Math.max(top, candidates));
  let search: Search = doc.searches[0];

  const query = el("select", {}, doc.searches.map((s, k) => el("option", { value: String(k), text: s.query })));
  const cat = catView(squares.index.float32, squares.index.binary, (n) => `The size of the index: a cat of ${grouped(squares.index.float32)} squares, ${grouped(n)} of them in colour`);
  const list = hitList((i) => oneLine(doc.sentences[i]), "The results, one sentence per row");
  const side = el("div", { class: "rc-side" });
  const panel = el("div", { class: "rc-panel", role: "tabpanel", id: `${id}-panel` });
  const tabs = searchTabs(board(doc, search, taken), panel);
  const unit = el("p", { class: "rc-unit-key" }, el("i", { class: "rc-square" }), squares.unit === 1 ? "1 byte" : `${grouped(squares.unit)} bytes`);
  // In the order in which a narrow window has them, but for the list: there the cat lies on it.
  panel.append(el("div", { class: "rc-sofa" }, el("label", { class: "rc-query turbo-pick" }, "Query ", query), el("div", { class: "rc-catbox" }, unit, cat.root)), side, list.root);

  // The candidates' slider: it changes what is rescored, with no call to the server.
  const slider = el("input", { type: "range", min: String(top), max: String(most), step: "10", value: String(taken) });
  const slid = el("output", { text: String(taken) });
  const dial = el("label", { class: "rc-dial" }, "Candidates ", slider, slid);
  dial.hidden = most < 2 * top;

  // What the frames say follows the query and the candidates.
  const frames = STEPS.map((step) => ({ says: saysAt(doc, search, step, taken) }));
  let grid = placeGrid(search.order.float32.slice(0, top), n);

  // The recall of every query, and the nearest sentences of the one that is chosen.
  const recalls = el("table", { class: "turbo-matrix rc-table rc-recalls", "aria-labelledby": `${id}-recall` });
  const nearest = el("table", { class: "turbo-matrix rc-table rc-nearest", "aria-labelledby": `${id}-nearest` });
  const recallCaption = el("p", { class: "vt-caption", id: `${id}-recall` });
  const nearestCaption = el("p", { class: "vt-caption", id: `${id}-nearest` });
  const recallBox = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "Recall, one query per row" }, recalls);
  const nearestBox = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The nearest sentences, one per row" }, nearest);
  const head = (names: string[]): HTMLElement => el("thead", {}, el("tr", {}, names.map((h) => el("th", { scope: "col", text: h }))));
  let recallEls: HTMLElement[] = [];
  let nearestEls: HTMLElement[] = [];

  let at = 0;
  const draw = (frame: number, ms: number): void => {
    at = frame;
    const step = STEPS[frame];
    const order = orderAt(search, step, taken);
    const places = placesIn(order.concat(search.order.binary.slice(order.length)));
    cat.show(colouredAt(squares, step, taken), ms);
    tabs.show(Math.min(frame, 3));
    list.show(hitsAt(doc, search, step, taken), SCORED[step], ms);
    grid.show(search.order.float32.slice(0, top).map((i) => places[i]), step === "candidates" || step === "rescored" ? taken : top, ms);
  };

  const told = narrated<number>(
    {
      frames,
      later: saysLater(doc, most),
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "Searching with smaller vectors",
      idle: IDLE,
      readings: doc.searches.flatMap((s) => s.order.float32.slice(0, top).map((i) => readsAt(doc, s, i))),
      reads: (sentence) => readsAt(doc, search, sentence),
      show: draw,
      light(sentence) {
        list.light(sentence);
        grid.light(sentence);
        nearestEls.forEach((tr, k) => tr.classList.toggle("lit", search.order.float32[k] === sentence));
      },
    },
    reduced,
  );

  const point = (sentence: number | null, by: Parameters<typeof howOf>[0]): void => told.point(sentence, howOf(by));
  const place = (): void => {
    side.replaceChildren(grid.root, dial);
    grid.onPoint(point);
  };
  const fill = (): void => {
    const { rows, average } = recallRows(doc, taken);
    recallCaption.textContent = `Recall@${top} for ${doc.searches.length === 1 ? "the query" : `the ${doc.searches.length} queries`}, with ${taken} candidates.`;
    recallEls = rows.map((r) => el("tr", {}, el("th", { scope: "row", text: r[0] }), r.slice(1).map((v) => el("td", { class: "num", text: v }))));
    recalls.replaceChildren(head(["query", "int8", "binary", "rescored"]), el("tbody", {}, recallEls), average ? el("tfoot", {}, el("tr", {}, el("th", { scope: "row", text: average[0] }), average.slice(1).map((v) => el("td", { class: "num", text: v })))) : "");
    recallEls.forEach((tr, k) => tr.classList.toggle("rc-now", doc.searches[k] === search));
    nearestCaption.textContent = `The ${top} sentences nearest to “${start(search.query)}”, and their places by the smaller vectors.`;
    nearestEls = nearestRows(doc, search).map((r) => el("tr", {}, el("td", { class: "num" }, placeMark(r[0], true)), el("td", { class: "rc-full", text: r[1] }), r.slice(2).map((v) => el("td", { class: "num", text: v }))));
    nearest.replaceChildren(head(["#", "sentence", "cosine", "place by int8", "bits that differ", "place by binary"]), el("tbody", {}, nearestEls));
  };
  const changed = (ms: number): void => {
    STEPS.forEach((step, k) => (frames[k] = { says: saysAt(doc, search, step, taken) }));
    tabs.fill(board(doc, search, taken));
    fill();
    recallWalk.rows(recallEls);
    nearestWalk.rows(nearestEls);
    draw(at, reduced ? 0 : ms);
    told.again();
  };
  fill();
  place();
  const recallWalk = rowWalk(recallBox, recallEls, (row) => recallEls.forEach((tr, k) => tr.classList.toggle("lit", k === row)));
  const nearestWalk = rowWalk(nearestBox, nearestEls, (i, by) => point(i === null ? null : search.order.float32[i], by));
  list.onPoint(point);
  tabs.onTab((k) => told.seek(k === 3 ? 4 : k));
  query.addEventListener("change", () => {
    search = doc.searches[Number(query.value)];
    told.point(null, "pick");
    grid = placeGrid(search.order.float32.slice(0, top), n);
    place();
    changed(0);
  });
  slider.addEventListener("input", () => {
    taken = Number(slider.value);
    slid.textContent = slider.value;
    // The slider shows what it changes: the candidates among the places.
    if (at < 3) told.seek(3);
    changed(240);
  });

  const legend = el(
    "p",
    { class: "turbo-legend rc-legend" },
    el("span", {}, placeMark("1", true), `one of the ${top} to find, with its place by float32`),
    el("span", {}, placeMark("11", false), "another sentence"),
    el("span", {}, el("i", { class: "rc-key-in" }), "taken by the search"),
  );
  const tables = el("div", { class: "vt-tables" }, recallCaption, recallBox, nearestCaption, nearestBox);
  return el(
    "div",
    { class: "rc-figure" },
    el("div", { class: "turbo-stage rc-stage" }, told.says, tabs.root, panel, told.clock, legend, told.line),
    tables,
  );
}
