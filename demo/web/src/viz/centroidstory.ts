// The frames of the `run centroids` figure: the examples as dots, each
// label's average found and normalized out to the globe's surface, the
// regions, then each new sentence landing in one. Everything here is
// numbers and sentences; the globe (learn/globe.ts) draws them.

import { centroids, classify, dot, type Centroid, type Labelled, type Verdict } from "./centroids.js";
import { inTurn, type Dot, type Link, type Pin, type Scene, type Wash } from "./scene.js";
import { add3, frame, place, scale3, unit3, type Placed, type Vec3 } from "./sphere.js";

/** What one answer holds, worked out once: it does not change with the temperature or the threshold. */
export interface Plan {
  examples: Labelled[];
  texts: string[];
  cents: Centroid[];
  /** Which centroid each example belongs to. */
  owner: number[];
  /** Each example's cosine to its own centroid. */
  own: number[];
  /** Each text's vector, for the verdicts. */
  vectors: number[][];
  /** Whether the globe holds every centroid whole, so its regions are the true ones. */
  exact: boolean;
  /** Where each example, text and centroid lands on the globe. */
  at: { examples: Placed[]; texts: Placed[]; cents: Vec3[] };
  /** How much of a typical text the globe keeps: the middle one's share. */
  kept: number;
}

/** How many texts land one to a frame; the rest land together in one more. */
export const SOLO = 12;

export function plan(examples: Labelled[], exampleVectors: number[][], texts: string[], textVectors: number[][]): Plan {
  const cents = centroids(examples.map((e) => e.label), exampleVectors);
  const owner = new Array<number>(examples.length).fill(0);
  cents.forEach((c, j) => c.members.forEach((i) => (owner[i] = j)));
  const { axes, exact } = frame(cents.map((c) => c.unit), [...exampleVectors, ...textVectors]);
  const placed = textVectors.map((v) => place(v, axes));
  const kepts = placed.map((p) => p.kept).sort((a, b) => a - b);
  return {
    examples,
    texts,
    cents,
    owner,
    own: exampleVectors.map((v, i) => dot(v, cents[owner[i]].unit)),
    vectors: textVectors,
    exact,
    at: { examples: exampleVectors.map((v) => place(v, axes)), texts: placed, cents: cents.map((c) => place(c.unit, axes).at) },
    kept: kepts.length ? kepts[Math.floor(kepts.length / 2)] : 1,
  };
}

/** What nearest-centroid classification says of each text at this temperature and threshold. */
export function verdicts(p: Plan, temperature: number, threshold: number): Verdict[] {
  return p.vectors.map((v) => classify(v, p.cents, temperature, threshold));
}

const f3 = (x: number): string => x.toFixed(3);
const count = (n: number, one: string, many = `${one}s`): string => `${n} ${n === 1 ? one : many}`;

/** A sentence in quotes, cut where a long one would crowd the line. */
function quoted(text: string): string {
  return `"${text.length > 90 ? `${text.slice(0, 87)}...` : text}"`;
}

/** `a, b and c`. */
function listed(items: string[]): string {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

const EXAMPLE = 4.6;
const TEXT = 7.5;

/**
 * Every frame, in order. `temperature` sets how hard the regions'
 * borders are drawn, as it sets how far apart the probabilities are;
 * `threshold` is the cosine below which a text gets no label.
 */
export function scenes(p: Plan, temperature: number, threshold: number): Scene[] {
  const said = verdicts(p, temperature, threshold);
  const k = p.cents.length;
  const middle = unit3(p.at.cents.reduce((s, c) => add3(s, c), [0, 0, 0] as Vec3), p.at.cents[0]);
  const up = p.at.cents[0];
  const toward = (at: Vec3, pull: number): Vec3 => unit3(add3(scale3(middle, 1 - pull), scale3(at, pull)), middle);
  // While a label is averaged it is seen from the side, near the top edge: the average inside the globe then shows clear of the surface.
  const beside = (at: Vec3): Vec3 => (k > 1 ? unit3(add3(scale3(middle, 1.25), scale3(at, -0.4)), middle) : toward(at, 0.3));

  const exampleDot = (i: number, opacity: number, known: boolean): Dot => ({
    id: `e${i}`,
    at: p.at.examples[i].at,
    hue: p.owner[i],
    size: EXAMPLE,
    fill: 1,
    halo: 0,
    opacity,
    lift: 0,
    tag: "",
    reads: `An example of ${p.examples[i].label}: ${quoted(p.examples[i].text)}${known ? ` Cosine to the ${p.examples[i].label} centroid: ${f3(p.own[i])}.` : ""}`,
  });
  const textDot = (i: number, halo: number): Dot => {
    const v = said[i];
    const label = p.cents[v.best].label;
    return {
      id: `t${i}`,
      at: p.at.texts[i].at,
      hue: v.under ? -1 : v.best,
      size: TEXT,
      fill: v.under ? 0 : 1,
      halo,
      opacity: 1,
      lift: 0,
      tag: String(i + 1),
      reads: `Text ${i + 1}: ${quoted(p.texts[i])} Nearest ${label}, cosine ${f3(v.cosines[v.best])}${v.under ? `, below the threshold of ${f3(threshold)}: no label.` : `, probability ${f3(v.probabilities[v.best])}.`}`,
      drops: true,
    };
  };
  const pin = (j: number, reach: number, spoke: number, name: string): Pin => ({
    id: `c${j}`,
    at: p.at.cents[j],
    reach,
    hue: j,
    opacity: 1,
    spoke,
    label: name,
    reads: `The ${p.cents[j].label} centroid: the average of ${count(p.cents[j].members.length, "example")}, of length ${f3(p.cents[j].length)} before it is normalized.`,
  });
  const chords = (j: number, windows: [number, number][]): Link[] =>
    p.cents[j].members.map((i, m) => ({ id: `m${i}`, dot: `e${i}`, pin: `c${j}`, hue: j, opacity: 0.85, drawn: 1, kind: "chord" as const, when: windows[m] }));
  const none: Wash = { sites: p.at.cents.map((at, j) => ({ at, hue: j })), sharp: p.kept / temperature, opacity: 0, spread: 0 };
  const wash: Wash = { ...none, opacity: 1, spread: 1 };

  const out: Scene[] = [];
  const turns = inTurn(p.examples.length);
  out.push({
    face: middle,
    up,
    dots: p.examples.map((_, i) => ({ ...exampleDot(i, 1, false), when: turns[i] })),
    pins: [],
    links: [],
    flash: [],
    wash: none,
    says: `${count(p.examples.length, "example sentence")}, each a dot where the model's vector puts it, coloured by the label we gave it. The model was never told the labels, and sentences with the same one already sit together.`,
  });

  // One centroid at a time. The first is shown in two steps; the rest in one.
  for (let j = 0; j < k; j++) {
    const c = p.cents[j];
    const size = c.members.length;
    const dots = p.examples.map((_, i) => exampleDot(i, p.owner[i] === j ? 1 : 0.3, false));
    const done = Array.from({ length: j }, (_, d) => pin(d, 1, 0, p.cents[d].label));
    const face = beside(p.at.cents[j]);
    const up = p.at.cents[j];
    if (j === 0 && size > 1) {
      out.push({
        face,
        up,
        dots,
        pins: [{ ...pin(j, c.length, 1, `average, length ${f3(c.length)}`), when: [0.45, 1] }],
        links: chords(j, inTurn(size, 0, 0.6)),
        flash: [],
        wash: none,
        says: f3(c.length) === "1.000"
          ? `The ${size} vectors of ${c.label} point in the same or nearly the same direction. The length of their average rounds to 1.000.`
          : `Add the ${count(size, "vector")} of ${c.label} and divide by ${size}. The average lies inside the globe: its length is ${f3(c.length)}, not 1, because the ${size} point in different directions.`,
      });
      out.push({
        face,
        up,
        dots,
        pins: [pin(j, 1, 0.45, c.label)],
        links: [],
        flash: [],
        wash: none,
        says: `Normalize the average to length 1 to put it on the globe. That point is the ${c.label} centroid.`,
      });
      continue;
    }
    out.push({
      face,
      up,
      dots,
      pins: [...done, { ...pin(j, 1, 0.45, c.label), from: c.length, when: [0.3, 1] }],
      links: [],
      flash: size > 1 ? chords(j, inTurn(size, 0, 0.5)).map((l) => ({ ...l, when: [l.when![0], 0.9] as [number, number] })) : [],
      wash: none,
      says:
        size > 1
          ? `${j === 0 ? "Average" : "The same for"} ${c.label}: the average of its ${count(size, "example")} has length ${f3(c.length)}, and normalizing it puts it on the surface.`
          : `${c.label} has one example, so its centroid is that sentence.`,
    });
  }

  const pins = p.cents.map((c, j) => pin(j, 1, 0, c.label));
  out.push({
    face: middle,
    up,
    dots: p.examples.map((_, i) => exampleDot(i, 1, true)),
    pins,
    links: [],
    flash: [],
    wash,
    says: `${k === 1 ? "With one centroid the whole globe is its region" : `Colour every point of the globe by the centroid nearest to it, and the globe splits into ${k} regions`}. A new sentence takes the label of the region it lands in.${p.exact ? "" : ` A globe holds three centroids exactly; with ${k} the colours under the dots are close, and the table is exact.`}`,
  });

  const solo = Math.min(p.texts.length, SOLO);
  for (let t = 0; t < solo; t++) {
    const v = said[t];
    const best = p.cents[v.best].label;
    const others = v.cosines.map((c, j) => `${f3(c)} to ${p.cents[j].label}`);
    out.push({
      face: toward(p.at.texts[t].at, 0.4),
      up,
      dots: [...p.examples.map((_, i) => exampleDot(i, 0.55, true)), ...Array.from({ length: t }, (_, i) => textDot(i, 0)), { ...textDot(t, 1), when: [0, 0.75] }],
      pins,
      links: [{ id: `a${t}`, dot: `t${t}`, pin: `c${v.best}`, hue: v.under ? -1 : v.best, opacity: 0.9, drawn: 1, kind: "arc", when: [0.65, 1] }],
      flash: [],
      wash,
      says: `${quoted(p.texts[t])} lands nearest ${best}: cosine ${listed(others)}.${v.under ? ` Its best is below the threshold of ${f3(threshold)}, so it gets no label.` : ""}`,
    });
  }

  const labelled = p.cents.map((c, j) => ({ label: c.label, n: said.filter((v) => !v.under && v.best === j).length })).filter((x) => x.n);
  const under = said.filter((v) => v.under).length;
  const rest = p.texts.length - solo;
  out.push({
    face: middle,
    up,
    dots: [...p.examples.map((_, i) => exampleDot(i, 0.7, true)), ...p.texts.map((_, i) => ({ ...textDot(i, 0), when: i >= solo ? inTurn(rest)[i - solo] : undefined }))],
    pins,
    links: [],
    flash: [],
    wash,
    says: `${rest > 0 ? `The other ${rest} land the same way. ` : ""}${count(p.texts.length, "new sentence")}: ${listed([...labelled.map((x) => `${x.n} ${x.label}`), ...(under ? [`${under} below the threshold, with no label`] : [])])}. Drag the globe to turn it, and point at a dot to read its sentence.`,
  });
  return out;
}
