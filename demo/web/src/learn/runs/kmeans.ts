// `turbo run kmeans`: every `text` through `ModelInfer`, then spherical
// k-means over the vectors, in this page, with the sums the server's
// trainer does (viz/kmeans.ts). The run plays on a globe: the centroids
// the seed picks, then iteration after iteration until nothing changes. The
// reader sets another seed and plays again; the dots stay where they
// are, and what changes is where the run starts and so where it ends.
// One button runs a range of seeds and stands their mean cosines side
// by side.

import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { GRPCInferenceService, ModelInferRequestSchema, type ModelInferRequest, type ModelInferResponse } from "../../gen/open_inference_grpc_pb.js";
import type { CapabilitiesResponse } from "../../gen/turbo_analysis_pb.js";
import { vectorsOf } from "../../vectors.js";
import { length, unit } from "../../viz/centroids.js";
import { kmeans, type Run } from "../../viz/kmeans.js";
import { cellHue, cellTag, kplan, kscenes, listed, type KPlan } from "../../viz/kmeansstory.js";
import { HUES } from "../../viz/scene.js";
import { clock, readingTimes } from "../clock.js";
import { recipe, type Settings } from "../contract.js";
import { where } from "../devices.js";
import { globe, hueName } from "../globe.js";
import { rowWalk } from "../rowwalk.js";
import { readIn } from "../readbar.js";

const FRAME_MS = 3000;
const MOVE_MS = 1300;
/** What a block that does not say gets. */
const K = 3;
const SEED = 1;
const RESTARTS = 50;
/** The most seeds one press compares: each is a whole run. */
const MOST_RESTARTS = 500;

function models(served: CapabilitiesResponse | null): string[] {
  return (served?.bundles ?? []).filter((b) => b.task === "TASK_EMBED").map((b) => b.name);
}

/** A setting that must be a whole number of at least `least`; `otherwise` when the block does not give it. */
export function whole(settings: Settings, key: string, otherwise: number, least: number): number {
  const text = settings.one(key);
  if (text === undefined) return otherwise;
  const value = Number(text);
  if (!/^\d+$/.test(text.trim()) || !Number.isSafeInteger(value) || value < least) throw new Error(`${key} must be a whole number of at least ${least}, not "${text}"`);
  return value;
}

/** What a request was made for: its texts and how they are to be clustered. */
const sent = new WeakMap<ModelInferRequest, { texts: string[]; k: number; seed: number; restarts: number }>();

const f3 = (x: number): string => x.toFixed(3);

/** One seed's run, as the comparison of seeds keeps it. */
export interface Outcome {
  seed: number;
  meanCosine: number;
  counts: number[];
  iterations: number;
}

/** The runs of seeds 1 to `restarts`, and which reach the best mean cosine (to within what the sums can tell apart). */
export function compare(rows: number[][], k: number, restarts: number): { outcomes: Outcome[]; best: number; reach: number[] } {
  const outcomes: Outcome[] = [];
  for (let seed = 1; seed <= restarts; seed++) {
    const run = kmeans(rows, k, seed);
    outcomes.push({ seed, meanCosine: run.meanCosine, counts: run.counts, iterations: run.passes.length });
  }
  const best = Math.max(...outcomes.map((o) => o.meanCosine));
  return { outcomes, best, reach: outcomes.filter((o) => best - o.meanCosine < 1e-9).map((o) => o.seed) };
}

export const kmeansRun = recipe<ModelInferRequest, ModelInferResponse>({
  method: GRPCInferenceService.method.modelInfer,
  off(settings, ctx) {
    const [want, served] = [settings.one("model"), models(ctx.served)];
    if (!ctx.served) return "";
    if (want && !served.includes(want)) return `The server does not serve the embedding model ${want}. Load it in the workbench's Models tab.`;
    return served.length ? "" : "No embedding model is loaded. Install and load one in the workbench's Models tab.";
  },
  picks(settings, ctx) {
    const texts = { kind: "lines" as const, key: "text", label: "Sentences to group, one per line", values: settings.all("text") };
    if (settings.one("model")) return [texts];
    const options = models(ctx.served).map((name) => ({ value: name, label: [name, where(ctx.served, name)].filter(Boolean).join(" on ") }));
    return [{ kind: "choice", key: "model", label: "Model", options }, texts];
  },
  request(settings, ctx) {
    const encoder = new TextEncoder();
    const texts = settings.all("text");
    const k = whole(settings, "k", K, 1);
    const seed = whole(settings, "seed", SEED, 0);
    const restarts = Math.min(MOST_RESTARTS, whole(settings, "restarts", RESTARTS, 0));
    if (texts.length < k) throw new Error(`k-means needs at least ${k} sentences to make ${k} clusters, and has ${texts.length}`);
    const request = create(ModelInferRequestSchema, {
      modelName: settings.one("model") ?? models(ctx.served)[0] ?? "",
      inputs: [{ name: "texts", datatype: "BYTES", shape: [BigInt(texts.length)], contents: { bytesContents: texts.map((t) => encoder.encode(t)) } }],
    });
    sent.set(request, { texts, k, seed, restarts });
    return request;
  },
  call: (request, ctx) => ctx.clients.inference.modelInfer(request, { signal: ctx.signal }),
  draw(box, answer, request, ctx) {
    const parts = sent.get(request);
    if (!parts) throw new Error("the request's sentences are not known");
    const raw = vectorsOf(answer, parts.texts.length);
    const scaled = raw.some((v) => Math.abs(length(v) - 1) > 1e-3);
    const p = kplan(parts.texts, raw.map(unit));
    const on = where(ctx.served, request.modelName);
    box.replaceChildren(
      el("p", { class: "turbo-note turbo-where", text: `${request.modelName} answered${on ? ` on ${on}` : ""}: ${raw.length} vectors of ${raw[0].length} numbers each${scaled ? ", scaled here to length 1" : ""}. The clustering is done in this page.` }),
      figure(p, parts.k, parts.seed, parts.restarts),
    );
  },
});

function figure(p: KPlan, k0: number, first: number, restarts: number): HTMLElement {
  let k = k0;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const says = el("p", { class: "turbo-says", role: "status" });
  const idle = "Point at a dot, a centroid or a row of the table to read it.";
  const pointed = el("p", { class: "turbo-pointed", text: idle });
  const ball = globe("Sentences grouped into clusters on a globe", reduced);
  const swatch = (hue: number): HTMLElement => el("i", { class: "turbo-swatch", style: `background: ${hueName(hue)}` });
  const legend = el("p", { class: "turbo-legend" });
  const key = (): void =>
    legend.replaceChildren(
      ...Array.from({ length: k }, (_, j) => el("span", {}, swatch(cellHue(j)), cellTag(j))),
      el("span", {}, el("i", { class: "turbo-swatch pin" }), "a centroid"),
      el("span", {}, el("i", { class: "turbo-swatch" }), "in no cluster yet"),
    );
  const ticker = el("div", {});
  const clusters = el("div", {});
  let frames = kscenes(p, kmeans(p.rows, k, first));
  let at = 0;
  key();
  let rows: HTMLElement[] = [];

  const point = (id: string | null): void => {
    const row = id?.startsWith("d") ? Number(id.slice(1)) : -1;
    rows.forEach((r, i) => r.classList.toggle("lit", i === row));
    readIn(pointed, [...frames[at].dots, ...frames[at].pins].find((d) => d.id === id)?.reads ?? idle, idle);
  };
  ball.onPoint(point);
  const aim = (id: string | null): void => {
    ball.point(id);
    point(id);
  };

  /** The clusters of a finished run, as the Rust program prints them: each sentence with its cluster and its cosine to that cluster's centroid. */
  const table = (run: Run): HTMLElement => {
    rows = new Array<HTMLElement>(p.texts.length);
    const body: HTMLElement[] = [];
    // The sentence each row of the table is, in the table's order.
    const order: number[] = [];
    for (let j = 0; j < k; j++) {
      p.texts.forEach((text, i) => {
        if (run.assign[i] !== j) return;
        let cosine = 0;
        for (let d = 0; d < p.rows[i].length; d++) cosine += p.rows[i][d] * run.centers[j][d];
        const row = el("tr", {}, el("td", {}, swatch(cellHue(j)), cellTag(j)), el("td", { class: "cell", text: f3(cosine) }), el("th", { scope: "row", text }));
        rows[i] = row;
        body.push(row);
        order.push(i);
      });
    }
    // Each seed's table comes with a box of its own, so its walk holds this table's rows and no other's.
    const box = el(
      "div",
      { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": `The clusters of seed ${run.seed}` },
      el(
        "table",
        { class: "turbo-matrix turbo-verdicts turbo-cells" },
        el("caption", { text: `Seed ${run.seed}: ${run.k === 1 ? `one cluster of ${run.counts[0]}` : `clusters of ${listed(run.counts.map(String))}`}, mean cosine ${f3(run.meanCosine)}, after ${run.passes.length} ${run.passes.length === 1 ? "iteration" : "iterations"}. Each sentence with its cluster and its cosine to that cluster's centroid.` }),
        el("tr", {}, el("th", { scope: "col", text: "cluster" }), el("th", { scope: "col", text: "cosine" }), el("th", { scope: "col", text: "sentence" })),
        body,
      ),
    );
    // The table is one Tab stop: the arrow keys on its box walk its rows, cluster by cluster as it shows them.
    rowWalk(box, body, (k) => aim(k === null ? null : `d${order[k]}`));
    return box;
  };

  /** Runs `seed` and plays it from the start. `moving`: whether the globe eases to the first frame. */
  let current = first;
  const play = (seed: number, moving: boolean): void => {
    current = seed;
    const run = kmeans(p.rows, k, seed);
    frames = kscenes(p, run);
    let opening = true;
    const next = clock(
      frames.length,
      (frame) => {
        at = frame;
        says.textContent = frames[at].says;
        ball.show(frames[at], opening ? (moving ? 1500 : 500) : MOVE_MS);
        opening = false;
      },
      { ms: FRAME_MS, times: readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS), label: "k-means on a globe", reduced, autoplay: true },
    );
    ticker.replaceChildren(next);
    clusters.replaceChildren(table(run));
    mark();
  };

  let bars: { seed: number; bar: HTMLElement }[] = [];
  // Another seed: the same dots, another start.
  const seedBox = el("input", { type: "number", min: "0", step: "1", value: String(first), inputmode: "numeric" });
  const again = el("button", { type: "button", class: "turbo-seed-run", text: "Play" });
  const bad = el("span", { class: "turbo-error", role: "alert" });
  // How many clusters: from one to as many as there are sentences, and no more than the palette tells apart.
  const most = Math.min(p.rows.length, HUES);
  const clusterBox = el("input", { type: "number", min: "1", max: String(most), step: "1", value: String(k), inputmode: "numeric" });
  const numberIn = (box: HTMLInputElement): number | null => {
    const value = Number(box.value);
    return /^\d+$/.test(box.value.trim()) && Number.isSafeInteger(value) ? value : null;
  };
  const strip = el("div", { class: "turbo-seeds" });
  const clearComparison = (): void => {
    strip.replaceChildren();
    strip.classList.remove("risen");
    bars = [];
  };
  clusterBox.addEventListener("input", clearComparison);
  const replay = (compareOnly = false): boolean => {
    const [seed, want] = [numberIn(seedBox), numberIn(clusterBox)];
    const fits = want !== null && want >= 1 && want <= most;
    bad.textContent = seed === null ? " A seed is a whole number, 0 or more." : fits ? "" : ` Clusters is a whole number from 1 to ${most}.`;
    if (seed === null || !fits) return false;
    if (compareOnly && want === k && seed === current) return true;
    if (want !== k) {
      // Another number of clusters: the seeds compared were for the old one.
      k = want;
      key();
      clearComparison();
    }
    play(seed, false);
    return true;
  };
  again.addEventListener("click", () => replay());
  for (const box of [seedBox, clusterBox]) box.addEventListener("keydown", (e) => e.key === "Enter" && replay());

  // Many seeds side by side: a bar for each, as tall as its mean cosine.
  const many = el("button", { type: "button", class: "turbo-seed-many", text: `Compare seeds 1 to ${restarts}` });
  const mark = (): void => bars.forEach((b) => b.bar.classList.toggle("now", b.seed === current));
  many.addEventListener("click", () => {
    if (!replay(true)) return;
    const { outcomes, best, reach } = compare(p.rows, k, restarts);
    const least = Math.min(...outcomes.map((o) => o.meanCosine));
    const span = Math.max(best - least, 1e-9);
    bars = outcomes.map((o, i) => {
      const reads = `Seed ${o.seed}: mean cosine ${f3(o.meanCosine)}, ${k === 1 ? `one cluster of ${o.counts[0]}` : `clusters of ${listed(o.counts.map(String))}`}, ${o.iterations} ${o.iterations === 1 ? "iteration" : "iterations"}`;
      // The shortest bar still shows: bars run from a fifth of the height to all of it.
      const bar = el("button", { type: "button", class: best - o.meanCosine < 1e-9 ? "turbo-seed best" : "turbo-seed", title: reads, "aria-label": `${reads}. Plays this seed.`, style: `--tall: ${(20 + (80 * (o.meanCosine - least)) / span).toFixed(1)}%; --wait: ${Math.min(i * 14, 900)}ms` });
      bar.addEventListener("click", () => {
        seedBox.value = String(o.seed);
        replay();
      });
      return { seed: o.seed, bar };
    });
    const summary = el("p", {
      class: "turbo-note",
      role: "status",
      text: `Of the ${restarts === 1 ? "one seed" : `${restarts} seeds`}, ${reach.length} ${reach.length === 1 ? "reaches" : "reach"} the best mean cosine, ${f3(best)}: ${reach.length > 8 ? `seeds ${reach.slice(0, 8).join(", ")} and ${reach.length - 8} more` : `seed${reach.length === 1 ? "" : "s"} ${listed(reach.map(String))}`}. The lowest is ${f3(least)}. Each bar is one seed, as tall as its mean cosine between those two; click one to play it.`,
    });
    const numbers = el(
      "details",
      { class: "turbo-more" },
      el("summary", { text: "The same as a table" }),
      el(
        "div",
        { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "Every seed's run" },
        el(
          "table",
          { class: "turbo-matrix" },
          el("tr", {}, el("th", { scope: "col", text: "seed" }), el("th", { scope: "col", text: "mean cosine" }), el("th", { scope: "col", text: "clusters" }), el("th", { scope: "col", text: "iterations" })),
          outcomes.map((o) => el("tr", {}, el("th", { scope: "row", text: String(o.seed) }), el("td", { class: "cell", text: f3(o.meanCosine) }), el("td", { text: o.counts.join(", ") }), el("td", { class: "cell", text: String(o.iterations) }))),
        ),
      ),
    );
    strip.classList.remove("risen");
    strip.replaceChildren(el("div", { class: "turbo-seed-bars", role: "group", "aria-label": `Seeds 1 to ${restarts} by mean cosine` }, bars.map((b) => b.bar)), summary, numbers);
    mark();
    // The bars rise once they are on the page.
    requestAnimationFrame(() => strip.classList.add("risen"));
  });

  play(first, true);
  return el(
    "div",
    { class: "turbo-kmeans" },
    el("div", { class: "turbo-stage" }, says, ball.root, legend, ticker, pointed),
    el("div", { class: "turbo-controls turbo-seed-row" }, el("label", { class: "turbo-pick" }, "Seed ", seedBox), el("label", { class: "turbo-pick" }, "Clusters ", clusterBox), again, restarts > 0 ? many : null, bad),
    strip,
    clusters,
  );
}
