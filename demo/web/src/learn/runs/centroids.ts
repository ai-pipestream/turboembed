// `turbo run centroids`: every `example` (`label: sentence`) and every
// `text` through `ModelInfer` in one call. Each label's examples are
// averaged into a centroid, each text takes the label of the centroid
// nearest to it, and the whole of it plays on a globe: the examples,
// each average normalized out to the surface, the regions, and each text
// landing in one. The numbers are in tables under the globe, and two
// sliders set the temperature of the softmax and the threshold below
// which a text gets no label.

import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { GRPCInferenceService, ModelInferRequestSchema, type ModelInferRequest, type ModelInferResponse } from "../../gen/open_inference_grpc_pb.js";
import type { CapabilitiesResponse } from "../../gen/turbo_analysis_pb.js";
import { short } from "../../short.js";
import { vectorsOf } from "../../vectors.js";
import { dot, labelled, length, unit, type Labelled } from "../../viz/centroids.js";
import { plan, scenes, verdicts, type Plan } from "../../viz/centroidstory.js";
import type { Link } from "../../viz/scene.js";
import { clock, readingTimes } from "../clock.js";
import { recipe, type Context, type Settings } from "../contract.js";
import { where } from "../devices.js";
import { globe, hueName } from "../globe.js";
import { rowWalk } from "../rowwalk.js";
import { readIn } from "../readbar.js";

/** The temperature and the threshold the block opens with. The Rust program prints its probabilities at the same temperature. */
export const TEMPERATURE = 0.1;
export const THRESHOLD = 0.15;
/** How long a frame stays while the figure plays, and how long the globe takes to move to it. */
const FRAME_MS = 3200;
const MOVE_MS = 1400;

/** The served embedding models, in the server's order. */
function models(served: CapabilitiesResponse | null): string[] {
  return (served?.bundles ?? []).filter((b) => b.task === "TASK_EMBED").map((b) => b.name);
}

/** What a request's sentences are: the examples first, then the texts. The answer is drawn from this. */
const sent = new WeakMap<ModelInferRequest, { examples: Labelled[]; texts: string[] }>();

/**
 * The slider's place for a temperature, and back: the slider moves
 * evenly from 0.01 to 1 by ratio, over places 0 to 100. It stops at
 * every `DIAL_STEP` places, because a temperature is shown to two
 * figures and closer places would show the same one twice.
 */
export const DIAL_STEP = 2;
export function dial(temperature: number): number {
  return Math.round(Math.log10(temperature) * 50) + 100;
}
export function temperatureAt(place: number): number {
  return Number((10 ** ((place - 100) / 50)).toPrecision(2));
}

const f3 = (x: number): string => x.toFixed(3);

/**
 * The mean cosine between every pair of `n` vectors of length 1 whose
 * average has length `length`: the length of an average says how much
 * its vectors agree, by length squared = (1 + (n - 1) x mean cosine) / n.
 */
export function between(n: number, length: number): number {
  return (n * length * length - 1) / (n - 1);
}

export const centroids = recipe<ModelInferRequest, ModelInferResponse>({
  method: GRPCInferenceService.method.modelInfer,
  off(settings, ctx) {
    const [want, served] = [settings.one("model"), models(ctx.served)];
    if (!ctx.served) return "";
    if (want && !served.includes(want)) return `The server does not serve the embedding model ${want}. Load it in the workbench's Models tab.`;
    return served.length ? "" : "No embedding model is loaded. Install and load one in the workbench's Models tab.";
  },
  picks(settings, ctx) {
    const examples = { kind: "lines" as const, key: "example", label: "Examples, one per line, as label: sentence", values: settings.all("example") };
    const texts = { kind: "lines" as const, key: "text", label: "New sentences to label, one per line", values: settings.all("text") };
    if (settings.one("model")) return [examples, texts];
    const options = models(ctx.served).map((name) => ({ value: name, label: [name, where(ctx.served, name)].filter(Boolean).join(" on ") }));
    return [{ kind: "choice", key: "model", label: "Model", options }, examples, texts];
  },
  request(settings, ctx) {
    const encoder = new TextEncoder();
    const examples = settings.all("example").map(labelled);
    const texts = settings.all("text");
    const all = [...examples.map((e) => e.text), ...texts];
    const request = create(ModelInferRequestSchema, {
      modelName: settings.one("model") ?? models(ctx.served)[0] ?? "",
      inputs: [{ name: "texts", datatype: "BYTES", shape: [BigInt(all.length)], contents: { bytesContents: all.map((t) => encoder.encode(t)) } }],
    });
    sent.set(request, { examples, texts });
    return request;
  },
  call: (request, ctx) => ctx.clients.inference.modelInfer(request, { signal: ctx.signal }),
  draw(box, answer, request, ctx) {
    const parts = sent.get(request);
    if (!parts) throw new Error("the request's sentences are not known");
    const { examples, texts } = parts;
    const raw = vectorsOf(answer, examples.length + texts.length);
    // A cosine is a plain sum of products only between vectors of length 1.
    const scaled = raw.some((v) => Math.abs(length(v) - 1) > 1e-3);
    const vectors = raw.map((v, i) => {
      const norm = length(v);
      if (!Number.isFinite(norm) || norm === 0) {
        const which = i < examples.length ? `example ${i + 1}` : `new sentence ${i + 1 - examples.length}`;
        throw new Error(`the vector for ${which} has no direction. Edit that text or try another model.`);
      }
      return unit(v);
    });
    const p = plan(examples, vectors.slice(0, examples.length), texts, vectors.slice(examples.length));
    const on = where(ctx.served, request.modelName);
    box.replaceChildren(
      el("p", { class: "turbo-note turbo-where", text: `${request.modelName} answered${on ? ` on ${on}` : ""}: ${vectors.length} vectors of ${vectors[0].length} numbers each${scaled ? ", scaled here to length 1" : ", each of length 1"}.` }),
      figure(p),
    );
  },
});

/** The globe with its clock, its sliders and its tables. */
function figure(p: Plan): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let [temperature, threshold, at] = [TEMPERATURE, THRESHOLD, 0];
  let frames = scenes(p, temperature, threshold);
  const says = el("p", { class: "turbo-says", role: "status" });
  const idle = "Point at a dot, a centroid or a row of the table to read it.";
  const pointed = el("p", { class: "turbo-pointed", text: idle });
  const ball = globe("Sentences and centroids on a globe", reduced);
  const show = (ms: number): void => {
    says.textContent = frames[at].says;
    ball.show(frames[at], ms);
  };
  // The first frame of a figure brought up by the reader's Run arrives moving; a later one moves from the frame before it.
  let first = true;
  const ticker = clock(
    frames.length,
    (frame) => {
      at = frame;
      show(first ? 1500 : MOVE_MS);
      first = false;
    },
    { ms: FRAME_MS, times: readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS), label: "Centroids on a globe", reduced, autoplay: true },
  );

  // A row of the table marks its dot out on the globe, as pointing at the dot marks the row.
  let aim: (id: string | null) => void = () => {};
  // The tables: the numbers the globe shows, and the ones it cannot.
  const k = p.cents.length;
  const swatch = (hue: number): HTMLElement => el("i", { class: "turbo-swatch", style: `background: ${hueName(hue)}` });
  const rows = p.texts.map((text, i) => {
    const cells = p.cents.map(() => el("td", { class: "cell" }));
    const label = el("td", { class: "verdict" });
    const probability = el("td", { class: "cell" });
    const row = el("tr", {}, el("th", { scope: "row", title: text }, el("span", { class: "turbo-clamp", text: `${i + 1}. ${text}` })), cells, label, probability);
    return { row, cells, label, probability };
  });
  const fill = (): void => {
    verdicts(p, temperature, threshold).forEach((v, i) => {
      const r = rows[i];
      v.cosines.forEach((c, j) => {
        r.cells[j].textContent = f3(c);
        r.cells[j].className = j === v.best ? "cell best" : "cell";
      });
      r.label.replaceChildren(v.under ? el("span", { class: "turbo-under", text: "no label" }) : el("span", {}, swatch(v.best), p.cents[v.best].label));
      r.probability.textContent = f3(v.probabilities[v.best]);
    });
  };
  const atTemperature = el("span", {});
  const probabilityHead = el("th", { scope: "col", class: "two-parts" }, el("span", { text: "probability" }), " ", atTemperature);
  const heads = (): void => void (atTemperature.textContent = `at T = ${temperature}`);
  const texts = el(
    "table",
    { class: "turbo-matrix turbo-verdicts" },
    el("caption", { text: "The probability is for the nearest label, even below the threshold. An exact tie goes to the first of the tied labels in the examples." }),
    el("tr", {}, el("th", { scope: "col", text: "new sentence" }), p.cents.map((c, j) => el("th", { scope: "col" }, swatch(j), c.label)), el("th", { scope: "col", text: "label" }), probabilityHead),
    rows.map((r) => r.row),
  );
  const cents = el(
    "table",
    { class: "turbo-matrix" },
    el("caption", { text: "Each centroid: how many examples it averages, the mean cosine between pairs of them, the length of their average before it is normalized, and the centroid's cosine to every centroid." }),
    el("tr", {}, el("th", { scope: "col", text: "centroid" }), el("th", { scope: "col", text: "examples" }), el("th", { scope: "col", text: "pairwise cosine" }), el("th", { scope: "col", text: "length" }), p.cents.map((c, j) => el("th", { scope: "col" }, swatch(j), c.label))),
    p.cents.map((c, i) =>
      el(
        "tr",
        {},
        el("th", { scope: "row" }, swatch(i), c.label),
        el("td", { class: "cell", text: String(c.members.length) }),
        el("td", { class: "cell", text: c.members.length > 1 ? f3(between(c.members.length, c.length)) : "" }),
        el("td", { class: "cell", text: f3(c.length) }),
        p.cents.map((o) => el("td", { class: "cell", text: f3(dot(c.unit, o.unit)) })),
      ),
    ),
  );
  const own = el(
    "table",
    { class: "turbo-matrix" },
    el("caption", { text: "Each example and its cosine to its own centroid." }),
    el("tr", {}, el("th", { scope: "col", text: "example" }), el("th", { scope: "col", text: "label" }), el("th", { scope: "col", text: "cosine to its centroid" })),
    p.examples.map((e, i) => el("tr", {}, el("th", { scope: "row", title: e.text, text: short(e.text, 52) }), el("td", {}, swatch(p.owner[i]), e.label), el("td", { class: "cell", text: f3(p.own[i]) }))),
  );

  // The two sliders. Neither moves a dot or a border: the temperature sets how far apart the probabilities are, the threshold who gets no label.
  const heat = el("input", { type: "range", min: "0", max: "100", step: String(DIAL_STEP), value: String(dial(temperature)) });
  const heatSays = el("output", { text: String(temperature) });
  const low = el("input", { type: "range", min: "0", max: "0.6", step: "0.01", value: String(threshold) });
  const lowSays = el("output", { text: threshold.toFixed(2) });
  const reset = (): void => {
    frames = scenes(p, temperature, threshold);
    show(260);
    fill();
    heads();
  };
  heat.addEventListener("input", () => {
    temperature = temperatureAt(Number(heat.value));
    heatSays.textContent = String(temperature);
    reset();
  });
  low.addEventListener("input", () => {
    threshold = Number(low.value);
    lowSays.textContent = threshold.toFixed(2);
    reset();
  });
  const dials = el(
    "div",
    { class: "turbo-dials" },
    el("label", {}, el("span", { text: "Temperature" }), heat, heatSays),
    el("label", {}, el("span", { text: "Threshold" }), low, lowSays),
  );

  // Pointing at a new sentence draws its line to every centroid, the heavier the larger that label's probability.
  const lines = (text: number): Link[] => {
    if (text < 0 || !frames[at].dots.some((d) => d.id === `t${text}`) || !frames[at].pins.length) return [];
    const v = verdicts(p, temperature, threshold)[text];
    return p.cents.map((_, j) => ({ id: `p${text}-${j}`, dot: `t${text}`, pin: `c${j}`, hue: j, opacity: 0.25 + 0.75 * v.probabilities[j], drawn: 1, kind: "arc" as const }));
  };
  const point = (id: string | null): void => {
    const text = id?.startsWith("t") ? Number(id.slice(1)) : -1;
    rows.forEach((r, i) => r.row.classList.toggle("lit", i === text));
    const dots = [...frames[at].dots, ...frames[at].pins];
    readIn(pointed, dots.find((d) => d.id === id)?.reads ?? idle, idle);
    ball.overlay(lines(text));
  };
  ball.onPoint(point);
  aim = (id) => {
    ball.point(id);
    point(id);
  };
  fill();
  heads();
  const legend = el(
    "p",
    { class: "turbo-legend" },
    p.cents.map((c, j) => el("span", {}, swatch(j), c.label)),
    el("span", {}, el("i", { class: "turbo-swatch pin" }), "a centroid"),
    el("span", {}, el("i", { class: "turbo-swatch big" }), "a new sentence"),
    el("span", {}, el("i", { class: "turbo-swatch hollow" }), "below the threshold"),
  );
  const scroll = (label: string, table: HTMLElement): HTMLElement => el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": label }, table);
  // The table of new sentences is one Tab stop: the arrow keys on its box walk its rows, each lighting its dot.
  const textsBox = scroll("The new sentences and their labels", texts);
  rowWalk(
    textsBox,
    rows.map((r) => r.row),
    (i) => aim(i === null ? null : `t${i}`),
  );
  return el(
    "div",
    { class: "turbo-centroids" },
    el("div", { class: "turbo-stage" }, says, ball.root, legend, ticker, pointed),
    dials,
    textsBox,
    scroll(`The ${k === 1 ? "centroid" : `${k} centroids`}`, cents),
    el("details", { class: "turbo-more" }, el("summary", { text: "The examples and their cosines" }), scroll("The examples", own)),
  );
}
