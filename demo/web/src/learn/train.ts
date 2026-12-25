// A small steam train, seen from the side: an engine and a wagon with
// what a call carries, the sentence on the way to the server and the
// vector on the way back.

import { n as px, s as svg } from "../viz/svg.js";

export interface Train {
  root: SVGSVGElement;
  /** Turns the wheels to where they are after `way` px. */
  roll(way: number): void;
}

/** The size of the picture, in px, and where its funnel is, from the left and from the top. */
export const TRAIN = { width: 96, height: 34, funnel: { x: 80, y: 2 } };

const BIG = 5.6;
const SMALL = 3.6;

/** The numbers of a vector as bars above and below a line: a picture of one, and not the answer's own. */
const BARS = [5, -4, 7, 3, -6, 6, -3, 4];

export function train(): Train {
  const wheel = (cx: number, r: number): SVGGElement => svg("g", { class: "tr-wheel" }, svg("circle", { cx, cy: px(33 - r), r }), svg("path", { d: `M${px(cx - r + 1)} ${px(33 - r)}H${px(cx + r - 1)}M${cx} ${px(33 - 2 * r + 1)}V32` }));
  const wheels = [...[8, 28].map((x) => ({ x, r: SMALL })), ...[52, 65, 78].map((x) => ({ x, r: BIG }))].map(({ x, r }) => ({ x, r, root: wheel(x, r) }));
  const rod = svg("path", { class: "tr-rod", d: "M52 0H78" });
  const root = svg(
    "svg",
    { class: "tr-train", width: TRAIN.width, height: TRAIN.height, viewBox: `0 0 ${TRAIN.width} ${TRAIN.height}`, "aria-hidden": "true" },
    svg("g", { class: "tr-letter" }, svg("path", { class: "tr-paper", d: "M5 5H26L31 10V22H5Z" }), svg("path", { class: "tr-words", d: "M9 10.5H22M9 14.2H27M9 17.9H24" })),
    svg("g", { class: "tr-vector" }, svg("path", { class: "tr-zero", d: "M3 14H34" }), ...BARS.map((up, i) => svg("rect", { x: 3.6 + i * 3.8, y: px(14 - Math.max(up, 0)), width: 2.8, height: Math.abs(up) }))),
    svg("path", { class: "tr-body", d: "M1 22H35V26.4H1Z" }),
    svg("path", { class: "tr-hook", d: "M35 25.4H43" }),
    svg("path", { class: "tr-body", d: "M43 26V6H57V11H82A6 6 0 0 1 86 15V26Z" }),
    svg("path", { class: "tr-glass", d: "M46.5 9H53.5V15H46.5Z" }),
    svg("path", { class: "tr-iron", d: "M41 6.4V3.4H59V6.4ZM77 11V5L75 1.6H86L84 5V11ZM65 11A4 4 0 0 1 73 11ZM41 25H89L95 32H88L86 27.4H41Z" }),
    ...wheels.map((w) => w.root),
    rod,
  );
  return {
    root,
    roll(way) {
      for (const { x, r, root: own } of wheels) own.setAttribute("transform", `rotate(${(((way / r) * 180) / Math.PI).toFixed(1)} ${x} ${px(33 - r)})`);
      const turn = way / BIG;
      rod.setAttribute("transform", `translate(${px(Math.cos(turn) * 2.6)} ${px(33 - BIG + Math.sin(turn) * 2.6)})`);
    },
  };
}
