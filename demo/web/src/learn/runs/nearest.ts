// `turbo run nearest`: the `query` and every `text` through `ModelInfer`
// in one call, every vector scaled to length 1, and the texts ranked by
// their cosine to the query. It plays on a globe with the query at the
// top: circles of one cosine round it, each text landing at its true
// angle from the query, then the ranking. Every number is in the table
// under the globe.

import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { GRPCInferenceService, ModelInferRequestSchema, type ModelInferRequest, type ModelInferResponse } from "../../gen/open_inference_grpc_pb.js";
import type { CapabilitiesResponse } from "../../gen/turbo_analysis_pb.js";
import { vectorsOf } from "../../vectors.js";
import { unitOrZero } from "../../viz/nearest.js";
import { NEAREST_HUE, QUERY_HUE, TEXT_HUE, f1, f3, nearPlan, nearScenes, quoted, type NearPlan } from "../../viz/neareststory.js";
import type { Link } from "../../viz/scene.js";
import { clock, readingTimes } from "../clock.js";
import { recipe, type Settings } from "../contract.js";
import { where } from "../devices.js";
import { globe, hueName } from "../globe.js";
import { rowWalk } from "../rowwalk.js";
import { readIn } from "../readbar.js";

/** How long a frame stays while the figure plays, and how long the globe takes to move to it. */
const FRAME_MS = 3200;
const MOVE_MS = 1400;

/** The served embedding models, in the server's order. */
function models(served: CapabilitiesResponse | null): string[] {
  return (served?.bundles ?? []).filter((b) => b.task === "TASK_EMBED").map((b) => b.name);
}

/** What the block says to a query of more than one line. */
const ONE_LINE = "Write the description on one line.";

/** The query and the texts the settings hold. Throws, saying what is missing, when either is, or when the query is more than one line. */
export function sentences(settings: Settings): { query: string; texts: string[] } {
  // A query box of two lines is refused here, before anything is sent, as the program refuses a second --query.
  if (settings.all("query").filter((q) => q.trim()).length > 1) throw new Error(ONE_LINE);
  const query = (settings.one("query") ?? "").trim();
  const texts = settings.all("text").map((t) => t.trim()).filter(Boolean);
  if (!query) throw new Error("there is no sentence to match: write one in the first box");
  if (!texts.length) throw new Error("there are no sentences to rank: write one or more in the second box, one per line");
  return { query, texts };
}

/** What a request's sentences are: the query first, then the texts. The answer is drawn from this. */
const sent = new WeakMap<ModelInferRequest, { query: string; texts: string[] }>();

export const nearest = recipe<ModelInferRequest, ModelInferResponse>({
  method: GRPCInferenceService.method.modelInfer,
  off(settings, ctx) {
    const [want, served] = [settings.one("model"), models(ctx.served)];
    if (!ctx.served) return "";
    if (want && !served.includes(want)) return `The server does not serve the embedding model ${want}. Load it in the workbench's Models tab.`;
    return served.length ? "" : "No embedding model is loaded. Install and load one in the workbench's Models tab.";
  },
  picks(settings, ctx) {
    const query = { kind: "lines" as const, key: "query", label: "The sentence to match", values: settings.all("query") };
    const texts = { kind: "lines" as const, key: "text", label: "Sentences to rank, one per line", values: settings.all("text") };
    if (settings.one("model")) return [query, texts];
    const options = models(ctx.served).map((name) => ({ value: name, label: [name, where(ctx.served, name)].filter(Boolean).join(" on ") }));
    return [{ kind: "choice", key: "model", label: "Model", options }, query, texts];
  },
  request(settings, ctx) {
    const encoder = new TextEncoder();
    const { query, texts } = sentences(settings);
    const all = [query, ...texts];
    const request = create(ModelInferRequestSchema, {
      modelName: settings.one("model") ?? models(ctx.served)[0] ?? "",
      inputs: [{ name: "texts", datatype: "BYTES", shape: [BigInt(all.length)], contents: { bytesContents: all.map((t) => encoder.encode(t)) } }],
    });
    sent.set(request, { query, texts });
    return request;
  },
  call: (request, ctx) => ctx.clients.inference.modelInfer(request, { signal: ctx.signal }),
  // The Embed tab takes texts one per line: the query first, then the texts.
  tab(settings) {
    const query = settings.one("query")?.trim();
    return { tab: "embed", label: "Embed", fields: { "embed-texts": [...(query ? [query] : []), ...settings.all("text")].join("\n") } };
  },
  draw(box, answer, request, ctx) {
    const parts = sent.get(request);
    if (!parts) throw new Error("the request's sentences are not known");
    const raw = vectorsOf(answer, parts.texts.length + 1);
    const vectors = raw.map(unitOrZero);
    const p = nearPlan(parts.query, vectors[0], parts.texts, vectors.slice(1));
    box.replaceChildren(el("p", { class: "turbo-note turbo-where", text: answered(request.modelName, where(ctx.served, request.modelName), parts, raw) }), figure(p));
  },
});

/**
 * The note over the figure: the model, the vectors and their length. A
 * cosine is a plain sum of products only between vectors of length 1,
 * so the others are scaled here; a vector of zeros cannot be, and stays
 * zeros, with a cosine of 0 to every other.
 */
export function answered(model: string, on: string, parts: { query: string; texts: string[] }, raw: number[][]): string {
  const length = (v: number[]): number => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
  const zeros = raw.flatMap((v, i) => (length(v) === 0 ? [i] : []));
  const rest = raw.filter((v) => length(v) > 0);
  const scaled = rest.some((v) => Math.abs(length(v) - 1) > 1e-3);
  const head = `${model} answered${on ? ` on ${on}` : ""}: ${raw.length} vectors of ${raw[0]?.length ?? 0} numbers each`;
  if (!zeros.length) return `${head}${scaled ? ", scaled here to length 1" : ", each of length 1"}.`;
  const which = (i: number): string => (i === 0 ? "The query" : `The sentence ${quoted(parts.texts[i - 1])}`);
  const said =
    zeros.length === 1
      ? `${which(zeros[0])} came back as all zeros: the model found nothing in it to read, so its cosine to ${zeros[0] === 0 ? "every sentence" : "the query"} is 0.000.`
      : `${zeros.length} sentences came back as all zeros: the model found nothing in them to read, so their cosines are 0.000.`;
  const others = rest.length ? (scaled ? " The others are scaled here to length 1." : " The others are of length 1.") : "";
  return `${head}. ${said}${others}`;
}

/** The globe with its clock and the ranking under it. */
function figure(p: NearPlan): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const frames = nearScenes(p);
  let at = 0;
  const says = el("p", { class: "turbo-says", role: "status" });
  const idle = "Point at a dot or a row of the table to read it.";
  const pointed = el("p", { class: "turbo-pointed", text: idle });
  const ball = globe("Sentences round the query on a globe", reduced);
  let first = true;
  const ticker = clock(
    frames.length,
    (frame) => {
      at = frame;
      says.textContent = frames[at].says;
      ball.show(frames[at], first ? 1500 : MOVE_MS);
      first = false;
    },
    // A frame with more words than the fixed time stays long enough to read them.
    { ms: FRAME_MS, times: readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS), label: "Sentences round the query", reduced, autoplay: true },
  );

  // A row of the table marks its dot out on the globe, as pointing at the dot marks the row.
  let aim: (id: string | null) => void = () => {};
  const best = p.ranking.order[0];
  const rows = p.ranking.order.map((i) => {
    const c = p.ranking.cosines[i];
    const bar = c > 0 ? el("span", { class: "turbo-cos-bar", style: `--share: ${Math.min(1, c).toFixed(4)}`, "aria-hidden": "true" }) : null;
    const row = el(
      "tr",
      { class: i === best ? "nearest" : "" },
      el("td", { class: "cell", text: String(p.ranking.ranks[i]) }),
      el("th", { scope: "row", title: p.texts[i] }, el("span", { class: "turbo-clamp", text: p.texts[i] })),
      el("td", { class: "cell turbo-cos" }, el("span", { class: "turbo-cos-number", text: f3(c) }), ...(bar ? [bar] : [])),
      el("td", { class: "cell", text: `${f1(p.ranking.degrees[i])}°` }),
    );
    return { i, row };
  });
  const table = el(
    "table",
    { class: "turbo-matrix turbo-verdicts turbo-nearest-table" },
    el("caption", { text: "Each sentence, nearest first: its cosine to the query and the angle between the two." }),
    el("tr", {}, el("th", { scope: "col", text: "rank" }), el("th", { scope: "col", text: "sentence" }), el("th", { scope: "col", text: "cosine" }), el("th", { scope: "col", text: "angle" })),
    rows.map((r) => r.row),
  );

  // Pointing at a sentence draws its way over the globe to the query.
  const lines = (text: number): Link[] => {
    if (text < 0 || !frames[at].dots.some((d) => d.id === `t${text}`)) return [];
    return [{ id: "pointed", dot: `t${text}`, pin: "q", hue: text === best && at === frames.length - 1 ? NEAREST_HUE : TEXT_HUE, opacity: 0.95, drawn: 1, kind: "arc" }];
  };
  const point = (id: string | null): void => {
    const text = id?.startsWith("t") ? Number(id.slice(1)) : -1;
    rows.forEach((r) => r.row.classList.toggle("lit", r.i === text));
    readIn(pointed, [...frames[at].dots, ...frames[at].pins].find((d) => d.id === id)?.reads ?? idle, idle);
    ball.overlay(lines(text));
  };
  ball.onPoint(point);
  aim = (id) => {
    ball.point(id);
    point(id);
  };
  const swatch = (hue: number, kind = ""): HTMLElement => el("i", { class: `turbo-swatch ${kind}`.trim(), style: `background: ${hueName(hue)}` });
  const legend = el(
    "p",
    { class: "turbo-legend" },
    el("span", {}, swatch(QUERY_HUE, "pin"), "the query"),
    el("span", {}, swatch(TEXT_HUE), "a sentence"),
    el("span", {}, swatch(NEAREST_HUE, "big"), "the nearest"),
    el("span", {}, el("i", { class: "turbo-swatch ring" }), "a circle of equal cosine"),
  );
  // The table is one Tab stop: the arrow keys on its box walk its rows, nearest first, each lighting its dot.
  const tableBox = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The sentences, nearest first" }, table);
  rowWalk(
    tableBox,
    rows.map((r) => r.row),
    (k) => aim(k === null ? null : `t${rows[k].i}`),
  );
  return el("div", { class: "turbo-centroids turbo-nearest" }, el("div", { class: "turbo-stage" }, says, ball.root, legend, ticker, pointed), tableBox);
}
