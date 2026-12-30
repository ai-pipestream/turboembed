// A dial: a ring with its marks, a hand that goes round it, and a number
// in the middle. The place where the hand has to stop has a badge.
// What moves the hand is the picture's own (learn/checkdial.ts).

import { n as px, s as svg } from "../viz/svg.js";

export interface Dial {
  root: SVGSVGElement;
  /** Puts the hand `turned` marks from the start, with a tail behind it that is `tail` marks long and less than one round, and `middle` in the middle. */
  set(turned: number, tail: number, middle: string): void;
}

/** The ring's radius, and how far out its marks, the hand and the names are. The picture is 144 wide. */
const RING = 48;
const HALF = 72;

const at = (turns: number, radius: number): [number, number] => [Math.sin(turns * 2 * Math.PI) * radius, -Math.cos(turns * 2 * Math.PI) * radius];
const point = (turns: number, radius: number): string => at(turns, radius).map(px).join(" ");

/** The path along the ring from `from` to `to`, in turns; `to` is not before `from`, and less than one turn on. */
export function arc(from: number, to: number, radius: number): string {
  if (to - from < 1e-4) return "";
  return `M${point(from, radius)}A${radius} ${radius} 0 ${to - from > 0.5 ? 1 : 0} 1 ${point(to, radius)}`;
}

/** A dial with `around` marks and `names` at some of them, on which the hand has to stop at `wants`. */
export function dial(around: number, names: readonly { at: number; name: string }[], wants: number): Dial {
  const named = new Set(names.map((n) => n.at));
  const ticks = Array.from({ length: around }, (_, i) => {
    const long = named.has(i);
    return svg("path", { class: long ? "cd-tick long" : "cd-tick", d: `M${point(i / around, RING - 4)}L${point(i / around, RING - (long ? 9 : 6.5))}` });
  });
  const words = names.map(({ at: i, name }) => {
    const [x, y] = at(i / around, RING + 14);
    return svg("text", { class: i === wants ? "cd-name wants" : "cd-name", x: px(x), y: px(y + 3.9) }, name);
  });
  const [x, y] = at(wants / around, RING + 14);
  const badge = svg("circle", { class: "cd-badge", cx: px(x), cy: px(y), r: 8.5 });
  // The tail is three arcs over each other, so it is strongest at the hand.
  const tails = [1, 0.62, 0.3].map(() => svg("path", { class: "cd-tail" }));
  const hand = svg("g", { class: "cd-hand" }, svg("path", { d: `M0 ${-RING + 22}V${-RING + 5}` }), svg("circle", { cx: 0, cy: -RING, r: 5.6 }));
  const middle = svg("text", { class: "cd-middle", x: 0, y: 8.5 });
  const halo = svg("circle", { class: "cd-halo", r: RING });
  const root = svg("svg", { class: "cd-dial", viewBox: `${-HALF} ${-HALF} ${2 * HALF} ${2 * HALF}`, "aria-hidden": "true" }, halo, svg("circle", { class: "cd-ring", r: RING }), badge, ...ticks, ...words, ...tails, hand, middle);
  return {
    root,
    set(turned, tail, text) {
      const to = (turned / around) % 1;
      const long = tail / around;
      hand.setAttribute("transform", `rotate(${px(to * 360)})`);
      tails.forEach((t, k) => t.setAttribute("d", arc(to - long * [1, 0.62, 0.3][k], to, RING)));
      middle.textContent = text;
    },
  };
}
