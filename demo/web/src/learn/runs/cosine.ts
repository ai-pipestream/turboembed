// `turbo run cosine`: two `text` lines through `ModelInfer` in one call,
// and their cosine added up in front of the reader: the two vectors as
// strips of bars, the product in each dimension, the total growing a
// group of dimensions at a time to the cosine, and last the products in
// order of size. The sum in eight parts and the largest products are tables
// under the strip.

import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { GRPCInferenceService, ModelInferRequestSchema, type ModelInferRequest, type ModelInferResponse } from "../../gen/open_inference_grpc_pb.js";
import type { CapabilitiesResponse } from "../../gen/turbo_analysis_pb.js";
import { vectorsOf } from "../../vectors.js";
import { length } from "../../viz/centroids.js";
import { unitOrZero } from "../../viz/nearest.js";
import { sum, type Sum } from "../../viz/sum.js";
import { f3, placesOf, story } from "../../viz/sumstory.js";
import { clock, readingTimes } from "../clock.js";
import { recipe, type Context, type Settings } from "../contract.js";
import { where } from "../devices.js";
import { rowWalk } from "../rowwalk.js";
import { readIn } from "../readbar.js";
import { reads, strip } from "../sumstrip.js";

/** How long a frame stays while the figure plays, and how long the strip takes to move to it. */
const FRAME_MS = 2600;
const MOVE_MS = 1200;

/** The served embedding models, in the server's order. */
function models(served: CapabilitiesResponse | null): string[] {
  return (served?.bundles ?? []).filter((b) => b.task === "TASK_EMBED").map((b) => b.name);
}

/** The model the block runs on: the one it names, else the first served. */
function model(settings: Settings, ctx: Context): string {
  return settings.one("model") ?? models(ctx.served)[0] ?? "";
}

/** What the block says to anything but two sentences. */
const PAIR = "This example compares two sentences. Put exactly two lines in the box.";

/** Throws unless the answer is two vectors of one width: the figure compares exactly two sentences. */
export function paired(vectors: number[][]): void {
  if (vectors.length !== 2 || vectors[0].length !== vectors[1].length || vectors[0].length === 0) throw new Error(PAIR);
}

export const cosine = recipe<ModelInferRequest, ModelInferResponse>({
  method: GRPCInferenceService.method.modelInfer,
  off(settings, ctx) {
    const [want, served] = [settings.one("model"), models(ctx.served)];
    if (!ctx.served) return "";
    if (want && !served.includes(want)) return `The server does not serve the embedding model ${want}. Load it in the workbench's Models tab.`;
    return served.length ? "" : "No embedding model is loaded. Install and load one in the workbench's Models tab.";
  },
  picks(settings, ctx) {
    const texts = { kind: "lines" as const, key: "text", label: "Two sentences, one per line", values: settings.all("text") };
    if (settings.one("model")) return [texts];
    const options = models(ctx.served).map((name) => ({ value: name, label: [name, where(ctx.served, name)].filter(Boolean).join(" on ") }));
    return [{ kind: "choice", key: "model", label: "Model", options }, texts];
  },
  request(settings, ctx) {
    const encoder = new TextEncoder();
    const texts = settings.all("text");
    // One line or three is refused here, before anything is sent.
    if (texts.length !== 2) throw new Error(PAIR);
    return create(ModelInferRequestSchema, {
      modelName: model(settings, ctx),
      inputs: [{ name: "texts", datatype: "BYTES", shape: [BigInt(texts.length)], contents: { bytesContents: texts.map((t) => encoder.encode(t)) } }],
    });
  },
  call: (request, ctx) => ctx.clients.inference.modelInfer(request, { signal: ctx.signal }),
  tab: (settings) => ({ tab: "embed", label: "Embed", fields: { "embed-texts": settings.all("text").join("\n") } }),
  draw(box, answer, request, ctx) {
    const sent = request.inputs[0]?.contents?.bytesContents.length ?? 0;
    if (sent !== 2) paired([]);
    const raw = vectorsOf(answer);
    paired(raw);
    // A vector of zeros stays zeros, as the program leaves it: every product is 0.
    const [a, b] = raw.map(unitOrZero);
    box.replaceChildren(el("p", { class: "turbo-note turbo-where", text: answered(request.modelName, where(ctx.served, request.modelName), raw) }), figure(sum(a, b)));
  },
});

/**
 * The note over the figure: the model, the two vectors and their length.
 * A cosine is a plain sum of products only between vectors of length 1,
 * so a vector of another length is scaled here; a vector of zeros cannot
 * be, and stays zeros.
 */
export function answered(model: string, on: string, raw: number[][]): string {
  const head = `${model} answered${on ? ` on ${on}` : ""}: 2 vectors of ${raw[0]?.length ?? 0} numbers each`;
  const zeros = raw.flatMap((v, i) => (length(v) === 0 ? [i + 1] : []));
  const rest = raw.filter((v) => length(v) > 0);
  const scaled = rest.some((v) => Math.abs(length(v) - 1) > 1e-3);
  if (!zeros.length) return `${head}${scaled ? ", scaled here to length 1" : ", each of length 1"}.`;
  const which = zeros.length === 2 ? "Both sentences" : `Sentence ${zeros[0]}`;
  const them = zeros.length === 2 ? "them" : "it";
  const other = rest.length ? (scaled ? " The other is scaled here to length 1." : " The other is of length 1.") : "";
  return `${head}. ${which} came back as all zeros: the model found nothing in ${them} to read. So every product is 0, and the cosine is 0.000.${other}`;
}

/** What the table of products holds: the largest and the most negative, as many of each as there are, up to five. */
export function topsCaption(largest: number, lowest: number): string {
  const words = ["no", "one", "two", "three", "four", "five"];
  const count = (k: number, one: string, many: string): string => (k === 1 ? one : `The ${words[k] ?? k} ${many}`);
  if (largest && lowest) return `${count(largest, "The largest product", "largest products")} and ${count(lowest, "the most negative", "most negative").replace(/^The/, "the")}.`;
  if (largest) return `${count(largest, "The largest product", "largest products")}. No product is negative.`;
  if (lowest) return `${count(lowest, "The most negative product", "most negative products")}. No product is positive.`;
  return "Every product is 0.";
}

const bar = (cls: string): HTMLElement => el("i", { class: `turbo-swatch bar ${cls}` });

/** The strip with its narration, key, clock and the line that reads one dimension, then the two tables. */
function figure(s: Sum): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const frames = story(s);
  let at = 0;
  const says = el("p", { class: "turbo-says", role: "status" });
  const pointed = el("p", { class: "turbo-pointed" });
  const sums = strip(s);

  // The sum in parts: the row of the group being added is lit.
  const groupRows = s.groups.map((g) => el("tr", {}, el("th", { scope: "row", text: placesOf(g) }), el("td", { class: "cell", text: f3(g.sum) }), el("td", { class: "cell", text: f3(g.total) })));
  const parts = el(
    "table",
    { class: "turbo-matrix turbo-sum-parts" },
    el("caption", { text: `The sum in ${s.groups.length === 8 ? "eight" : s.groups.length} parts.` }),
    el("tr", {}, el("th", { scope: "col", text: "dimensions" }), el("th", { scope: "col", text: "adds" }), el("th", { scope: "col", text: "total so far" })),
    groupRows,
  );

  // Up to five largest products and five most negative; pointing at a row puts the cursor on its column.
  const largest = s.order.filter((i) => s.products[i] > 0).slice(0, 5);
  const lowest = [...s.order].reverse().filter((i) => s.products[i] < 0).slice(0, 5);
  const productRows = new Map<number, HTMLElement>();
  const row = (i: number): HTMLElement => {
    const sign = s.products[i] > 0 ? "pos" : "neg";
    const r = el(
      "tr",
      {},
      el("th", { scope: "row", text: String(i + 1) }),
      el("td", { class: "cell", text: f3(s.a[i]) }),
      el("td", { class: "cell", text: f3(s.b[i]) }),
      el("td", { class: "cell" }, bar(sign), f3(s.products[i])),
    );
    productRows.set(i, r);
    return r;
  };
  const tops = el(
    "table",
    { class: "turbo-matrix turbo-sum-tops" },
    el("caption", { text: topsCaption(largest.length, lowest.length) }),
    el("tr", {}, el("th", { scope: "col", text: "dimension" }), el("th", { scope: "col", text: "sentence 1" }), el("th", { scope: "col", text: "sentence 2" }), el("th", { scope: "col", text: "product" })),
    el("tbody", {}, largest.map(row)),
    el("tbody", {}, lowest.map(row)),
  );

  // The line under the strip reads the dimension under the cursor, its total in the order the frame stands in.
  let place: number | null = null;
  const idle = reads(s, null, false);
  const point = (p: number | null): void => {
    place = p;
    readIn(pointed, reads(s, p, frames[at].sorted), idle);
    productRows.forEach((r, i) => r.classList.toggle("lit", i === p));
  };
  sums.onPoint(point);

  // The strip grows in on the first frame; a later frame moves from the one before it.
  const show = (ms: number): void => {
    says.textContent = frames[at].says;
    groupRows.forEach((r, g) => r.classList.toggle("lit", g === frames[at].group));
    sums.show(frames[at], reduced ? 0 : ms);
    point(place);
  };
  const ticker = clock(
    frames.length,
    (frame) => {
      at = frame;
      show(MOVE_MS);
    },
    // A frame with more words than the fixed time stays long enough to read them.
    { ms: FRAME_MS, times: readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS), label: "One cosine, added up", reduced, autoplay: true },
  );

  const legend = el(
    "p",
    { class: "turbo-legend" },
    el("span", {}, bar("a"), "sentence 1"),
    el("span", {}, bar("b"), "sentence 2"),
    el("span", {}, bar("pos"), "a positive product"),
    el("span", {}, bar("neg"), "a negative product"),
    el("span", {}, el("i", { class: "turbo-swatch", style: "background: var(--hue-3); border-radius: 0; clip-path: polygon(50% 0, 100% 100%, 0 100%)" }), "marks where a product is negative"),
    el("span", {}, el("i", { class: "turbo-swatch line" }), "the total so far"),
  );
  const scroll = (label: string, table: HTMLElement): HTMLElement => el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": label }, table);
  // The table of products is one Tab stop: the arrow keys on its box walk its rows, the largest first, each putting the cursor on its dimension.
  const topsBox = scroll("The largest and the most negative products", tops);
  const places = [...largest, ...lowest];
  rowWalk(
    topsBox,
    places.map((i) => productRows.get(i)!),
    (k) => sums.point(k === null ? null : places[k]),
  );
  return el(
    "div",
    { class: "turbo-cosine" },
    el("div", { class: "turbo-stage" }, says, sums.root, legend, ticker, pointed),
    el("div", { class: "turbo-sum-tables" }, scroll("The sum in parts", parts), topsBox),
  );
}
