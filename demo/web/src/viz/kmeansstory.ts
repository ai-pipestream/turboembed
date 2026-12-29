// The frames of the `run kmeans` figure: the sentences as dots with no
// label, the centroids the seed picks, then each iteration of k-means:
// every sentence joins its nearest centroid, and every centroid moves to
// the average of its sentences. The run itself is viz/kmeans.ts; this turns
// it into scenes and sentences for the globe.
//
// The globe keeps the three main directions of the sentences
// themselves, which no seed changes: the dots stay where they are from
// one seed to the next, and only the centroids and the colours differ.

import type { Run } from "./kmeans.js";
import { HUES, inTurn, type Dot, type Link, type Pin, type Scene, type Wash } from "./scene.js";
import { add3, frame, place, unit3, type Placed, type Vec3 } from "./sphere.js";

/** The sentences and where each lands on the globe. */
export interface KPlan {
  texts: string[];
  /** Each sentence's vector, at length 1. */
  rows: number[][];
  axes: number[][];
  at: Placed[];
  /** The direction the globe faces: the middle of the dots. */
  face: Vec3;
}

export function kplan(texts: string[], rows: number[][]): KPlan {
  const { axes } = frame(rows, rows);
  const at = rows.map((r) => place(r, axes));
  return { texts, rows, axes, at, face: unit3(at.reduce((s, p) => add3(s, p.at), [0, 0, 0] as Vec3)) };
}

/** The colour of cluster `j`: not the first colours of the palette, which another figure of the same lesson gives to labels. A cluster is a number, not a label. */
export function cellHue(j: number): number {
  return (j + 3) % HUES;
}

/** The name of cluster `j`, as the trainer tags it: after its Voronoi cell, the region nearest its centroid. */
export function cellTag(j: number): string {
  return `cell_${j}`;
}

const f3 = (x: number): string => x.toFixed(3);
const count = (n: number, one: string, many = `${one}s`): string => `${n} ${n === 1 ? one : many}`;

function quoted(text: string, most: number): string {
  return `"${text.length > most ? `${text.slice(0, most - 3)}...` : text}"`;
}

/** `a, b and c`. */
export function listed(items: string[]): string {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** How many of the sentences that change cluster a frame names; the rest are counted. */
const NAMED = 2;

/** How far the pool of colour under a centroid reaches, in radians, before it has faded. */
const POOL = 0.7;

/** Every frame of `run`, in order. */
export function kscenes(p: KPlan, run: Run): Scene[] {
  const n = p.rows.length;
  const up: Vec3 = [0, 1, 0];
  // Under each centroid a pool of its cluster's colour, which travels with it. It is light, not a region: on a globe
  // that keeps three directions of many, the ground nearest a centroid is not always where its sentences are drawn.
  const pools = (pins: Pin[], when?: [number, number]): Wash =>
    pins.length
      ? { sites: pins.map((x) => ({ at: x.at, hue: x.hue })), sharp: 9, opacity: 0.72, spread: 1, pool: POOL, ...(when ? { when } : {}) }
      : { sites: [], sharp: 1, opacity: 0, spread: 0 };
  const scene = (dots: Dot[], pins: Pin[], links: Link[], says: string, travel?: [number, number]): Scene => ({ face: p.face, up, dots, pins, links, flash: [], wash: pools(pins, travel), says });
  const grey = (i: number): Dot => ({ id: `d${i}`, at: p.at[i].at, hue: -1, size: 5.6, fill: 1, halo: 0, opacity: 1, lift: 0, tag: "", reads: `${quoted(p.texts[i], 120)} In no cluster yet.` });
  const inCluster = (i: number, cluster: number, centroid: number[], halo: number): Dot => ({
    ...grey(i),
    hue: cellHue(cluster),
    halo,
    reads: `${quoted(p.texts[i], 120)} In ${cellTag(cluster)}, cosine ${f3(dot(p.rows[i], centroid))} to its centroid.`,
  });
  const pin = (j: number, at: Vec3, reads: string): Pin => ({ id: `k${j}`, at, reach: 1, hue: cellHue(j), opacity: 1, spoke: 0, label: cellTag(j), reads });
  const link = (i: number, cluster: number): Link => ({ id: `l${i}-${cluster}`, dot: `d${i}`, pin: `k${cluster}`, hue: cellHue(cluster), opacity: 0.55, drawn: 1, kind: "arc" });
  const sizes = (counts: number[]): string => (counts.length === 1 ? `one cluster of ${counts[0]}` : `clusters of ${listed(counts.map(String))}`);

  const out: Scene[] = [];
  const turns = inTurn(n);
  out.push(
    scene(
      p.texts.map((_, i) => ({ ...grey(i), when: turns[i] })),
      [],
      [],
      `${count(n, "sentence")} with no labels, each a dot where its vector puts it. k-means will group them into ${count(run.k, "cluster")} without being told what any of them is about.`,
    ),
  );

  // The picks: sentences taken as the first centroids.
  const picked = new Map(run.picks.map((row, j) => [row, j]));
  const pickTurns = inTurn(run.k);
  out.push(
    scene(
      p.texts.map((_, i) => (picked.has(i) ? { ...inCluster(i, picked.get(i)!, p.rows[i], 0.9), reads: `${quoted(p.texts[i], 120)} Picked as the first centroid of ${cellTag(picked.get(i)!)}.` } : grey(i))),
      run.picks.map((row, j) => ({ ...pin(j, p.at[row].at, `The centroid of ${cellTag(j)} starts at ${quoted(p.texts[row], 120)}`), when: pickTurns[j] })),
      [],
      `Seed ${run.seed} picks ${run.k === 1 ? "one sentence as the first centroid" : `${run.k} of the sentences as the first centroids. The first is drawn at random, and each next one is likelier the farther it lies from those already picked (k-means++)`}. Point at a centroid to read its sentence.`,
    ),
  );

  const centroidsAt = (centroids: number[][]): Vec3[] => centroids.map((c) => place(c, p.axes).at);
  const describe = (j: number, size: number): string =>
    size === 0
      ? `${cellTag(j)} is empty. Its centroid restarts at a sentence the seed picks.`
      : `The centroid of ${cellTag(j)}, a cluster of ${count(size, "sentence")}.`;
  let pins = run.picks.map((row, j) => pin(j, p.at[row].at, `The centroid of ${cellTag(j)}, at ${quoted(p.texts[row], 120)}`));
  run.passes.forEach((pass, at) => {
    const number = at + 1;
    const before = at === 0 ? run.start : run.passes[at - 1].centers;
    const moved = new Set(pass.moved);
    const placed = centroidsAt(pass.centers);
    const after = pass.centers.map((_, j) => pin(j, placed[j], describe(j, pass.counts[j])));
    const lost = pass.counts.map((c, j) => (c === 0 ? cellTag(j) : "")).filter(Boolean);
    const restart = lost.length ? ` ${listed(lost)} took no sentence, so ${lost.length === 1 ? "its centroid starts" : "their centroids start"} again at a sentence the seed picks.` : "";
    if (at === 0) {
      const draws = inTurn(n);
      out.push(
        scene(
          p.texts.map((_, i) => inCluster(i, pass.assign[i], before[pass.assign[i]], 0)),
          pins,
          p.texts.map((_, i) => ({ ...link(i, pass.assign[i]), when: draws[i] })),
          `Iteration 1, first half: every sentence joins the centroid nearest to it by cosine. That makes ${sizes(pass.counts)}.`,
        ),
      );
      out.push(
        scene(
          p.texts.map((_, i) => inCluster(i, pass.assign[i], pass.centers[pass.assign[i]], 0)),
          after,
          p.texts.map((_, i) => link(i, pass.assign[i])),
          `Iteration 1, second half: each nonempty cluster gets the average of its sentences, normalized to length 1, as its new centroid.${restart}`,
        ),
      );
    } else if (pass.moved.length) {
      const names = pass.moved.slice(0, NAMED).map((i) => `${quoted(p.texts[i], 40)} to ${cellTag(pass.assign[i])}`);
      if (pass.moved.length > NAMED) names.push(`${pass.moved.length - NAMED} more`);
      out.push(
        scene(
          p.texts.map((_, i) => ({ ...inCluster(i, pass.assign[i], pass.centers[pass.assign[i]], moved.has(i) ? 1 : 0), when: [0, 0.45] as [number, number] })),
          after.map((x) => ({ ...x, when: [0.5, 1] as [number, number] })),
          p.texts.map((_, i) => ({ ...link(i, pass.assign[i]), when: [0.1, 0.5] as [number, number] })),
          `Iteration ${number}: the centroids moved, so ${pass.moved.length === 1 ? "one sentence is" : `${pass.moved.length} sentences are`} now nearer another centroid and ${pass.moved.length === 1 ? "changes" : "change"} cluster: ${listed(names)}. Then the centroids move again.${restart}`,
          [0.5, 1],
        ),
      );
    }
    pins = after;
  });

  const ending = run.converged
    ? run.passes.length > 1
      ? `Iteration ${run.passes.length} changes nothing, so the run stops.`
      : run.k === 1
        ? "With one centroid nothing can change, so the run stops."
        : "Every sentence stayed in the first cluster, so the run stops after one iteration."
    : `The run stops after ${run.passes.length} iterations, the most the trainer makes, with sentences still changing cluster.`;
  out.push(
    scene(
      p.texts.map((_, i) => inCluster(i, run.assign[i], run.centers[run.assign[i]], 0)),
      centroidsAt(run.centers).map((at, j) => pin(j, at, describe(j, run.counts[j]))),
      p.texts.map((_, i) => link(i, run.assign[i])),
      `${ending} ${sizes(run.counts)[0].toUpperCase()}${sizes(run.counts).slice(1)}; mean cosine ${f3(run.meanCosine)}: each sentence's cosine to its own centroid, averaged.`,
    ),
  );
  return out;
}
