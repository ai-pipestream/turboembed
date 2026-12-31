// The frames of the `run nearest` figure: the query at the top of a
// globe with circles of one cosine round it, each text landing at its
// true angle from the query, then the ranking. Everything here is
// numbers and sentences; the globe (learn/globe.ts) draws them.

import { short } from "../short.js";
import { camera, placement, rank, RINGS, POLE, type Camera, type Ranking } from "./nearest.js";
import { inTurn, type Dot, type Link, type Pin, type Ring, type Scene, type Wash } from "./scene.js";
import type { Vec3 } from "./sphere.js";

/** What one answer holds, worked out once. */
export interface NearPlan {
  query: string;
  texts: string[];
  ranking: Ranking;
  /** Where each text stands on the globe. */
  at: Vec3[];
  camera: Camera;
}

/** The plan for `query` and `texts` from their vectors, each of length 1 (or zeros). */
export function nearPlan(query: string, queryVector: number[], texts: string[], textVectors: number[][]): NearPlan {
  const ranking = rank(queryVector, textVectors);
  const placed = placement(queryVector, textVectors, ranking);
  const first = ranking.order[0];
  return { query, texts, ranking, at: placed.at, camera: camera(placed.at, first === undefined ? 0 : placed.longitude[first]) };
}

/** The palette places: the query, a sentence, and the nearest. */
export const QUERY_HUE = 5;
export const TEXT_HUE = 0;
export const NEAREST_HUE = 1;
const TEXT = 6.6;
const NEAREST = 9.4;

export const f3 = (x: number): string => x.toFixed(3);
export const f1 = (x: number): string => x.toFixed(1);

/** A sentence in quotes, cut to fit the line under the clock. */
export function quoted(text: string): string {
  return `"${short(text, 64)}"`;
}

/** `text` ending as a sentence does: a full stop added unless it already ends in one. */
export function stopped(text: string): string {
  return /[.!?]["')\]]*$/.test(text.trim()) ? text.trim() : `${text.trim()}.`;
}

/** How dot `i` reads to a screen reader and in the line under the globe: by its rank, the number its tag and its row of the table show. */
export function readsOf(p: NearPlan, i: number): string {
  const r = p.ranking;
  return `Rank ${r.ranks[i]} of ${p.texts.length}: ${stopped(p.texts[i])} Cosine to the query ${f3(r.cosines[i])}, an angle of ${f1(r.degrees[i])} degrees.`;
}

/** What frame 1 + `i` says as text `i` lands. */
export function landing(p: NearPlan, i: number): string {
  const [c, d] = [p.ranking.cosines[i], p.ranking.degrees[i]];
  return `${quoted(p.texts[i])} lands ${f1(d)}° from the query${c < 0 ? ", beyond the widest circle" : ""}: cosine ${f3(c)}.`;
}

/** What the last frame says: the nearest, the next, and the rest. */
export function summary(p: NearPlan): string {
  const { order, cosines, degrees } = p.ranking;
  if (p.texts.length === 1) return `The only sentence is ${f1(degrees[0])}° from the query: cosine ${f3(cosines[0])}.`;
  const [a, b] = order;
  const head = `The nearest is ${quoted(p.texts[a])} at ${f3(cosines[a])}. The next is ${quoted(p.texts[b])} at ${f3(cosines[b])}`;
  const rest = p.texts.length - 2;
  if (!rest) return `${head}.`;
  const third = f3(cosines[order[2]]);
  return rest === 1 ? `${head}, and the other is at ${third}.` : `${head}, and the other ${rest} are at ${third} or less.`;
}

/** Every frame, in order: the query and its circles, each text landing, then the ranking. */
export function nearScenes(p: NearPlan): Scene[] {
  const { face, up } = p.camera;
  const nearest = p.ranking.order[0];
  const pin: Pin = { id: "q", at: POLE, reach: 1, hue: QUERY_HUE, opacity: 1, spoke: 0, label: "query", reads: `The query: ${stopped(p.query)}` };
  const turns = inTurn(RINGS.length, 0.15, 1);
  const rings: Ring[] = RINGS.map((c) => ({ id: `r${c}`, at: POLE, cosine: c, opacity: c === 0 ? 1 : 0.8, label: String(c) }));
  const pool: Wash = { sites: [{ at: POLE, hue: QUERY_HUE }], sharp: 9, opacity: 0.7, spread: 1, pool: 0.62 };
  const text = (i: number, halo: number): Dot => ({
    id: `t${i}`,
    at: p.at[i],
    hue: TEXT_HUE,
    size: TEXT,
    fill: 1,
    halo,
    opacity: 1,
    lift: 0,
    tag: "",
    reads: readsOf(p, i),
    drops: true,
  });
  const scene = (dots: Dot[], links: Link[], flash: Link[], says: string, ringsNow: Ring[] = rings): Scene => ({ face, up, dots, pins: [pin], links, flash, wash: pool, rings: ringsNow, says });

  const out: Scene[] = [
    scene(
      [],
      [],
      [],
      "The query is at the top of the globe. Every point on a circle has the same cosine to the query: 0.75, 0.5, 0.25 and, on the widest, 0.",
      rings.map((r, k) => ({ ...r, when: turns[k] })),
    ),
  ];
  out[0].pins = [{ ...pin, when: [0, 0.45] }];
  p.texts.forEach((_, i) => {
    const dots = [...Array.from({ length: i }, (_, j) => text(j, 0)), { ...text(i, 1), when: [0, 0.75] as [number, number] }];
    const flash: Link[] = [{ id: `f${i}`, dot: `t${i}`, pin: "q", hue: TEXT_HUE, opacity: 0.9, drawn: 1, kind: "arc", when: [0.55, 1] }];
    out.push(scene(dots, [], flash, landing(p, i)));
  });
  const ranked = p.texts.map((_, i) => {
    const d = text(i, i === nearest ? 1 : 0);
    const tag = String(p.ranking.ranks[i]);
    return i === nearest ? { ...d, tag, hue: NEAREST_HUE, size: NEAREST } : { ...d, tag };
  });
  const arc: Link[] = nearest === undefined ? [] : [{ id: "best", dot: `t${nearest}`, pin: "q", hue: NEAREST_HUE, opacity: 0.95, drawn: 1, kind: "arc", when: [0.35, 1] }];
  out.push(scene(ranked, arc, [], summary(p)));
  return out;
}
