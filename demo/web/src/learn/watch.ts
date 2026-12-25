// A pocket watch on its chain: a dial with an hour hand, a minute hand
// and a small dial for the seconds, drawn at twelve. It fills the way
// its minute hand and its small hand have gone since then, so that an
// angle is seen as a slice of the dial.

import { n as px, s as svg } from "../viz/svg.js";

export interface Watch {
  root: SVGSVGElement;
  /** What swings: the chain and the watch, about the top of the chain. */
  swings: SVGGElement;
  /** The ring round the dial that lights up when a vector arrives, and the light that comes down the chain to it. */
  ring: SVGCircleElement;
  spark: SVGCircleElement;
  /** Puts the hands at `seconds` after twelve. */
  set(seconds: number): void;
}

/** How far up the chain goes from the middle of the dial, and how far down the case. The picture is 200 wide. */
export const TOP = 166;
const FOOT = 104;
/** The radius of the case, of the face, and of the small dial, whose middle is this far under the big one's. */
const CASE = 92;
const FACE = 80;
const SMALL = 21.5;
const DOWN = 37;

const at = (turns: number, radius: number): string => `${px(Math.sin(turns * 2 * Math.PI) * radius)} ${px(-Math.cos(turns * 2 * Math.PI) * radius)}`;

/** The part of a dial that a hand has gone over since twelve, less than all of it: a slice of `turns`, nothing for none. */
const slice = (turns: number, radius: number): string => (turns > 0 ? `M0 0L0 ${-radius}A${radius} ${radius} 0 ${turns > 0.5 ? 1 : 0} 1 ${at(turns, radius)}Z` : "");

const HOURS = ["XII", "I", "II", "III", "IIII", "V", "", "VII", "VIII", "IX", "X", "XI"];

let made = 0;

export function watch(): Watch {
  const id = `tw-silver-${++made}`;
  const stop = (offset: string, tone: string): SVGStopElement => svg("stop", { offset, class: `tw-${tone}` });
  const silver = svg("linearGradient", { id, x1: "0", y1: "0", x2: "1", y2: "1" }, stop("0", "bright"), stop("0.35", "mid"), stop("0.55", "bright"), stop("1", "dark"));

  // The chain: links seen from the front and from the side by turns.
  const links: SVGElement[] = [];
  for (let y = -TOP + 5, k = 0; y < -117; y += 7.4, k++) links.push(k % 2 ? svg("path", { class: "tw-link side", d: `M0 ${px(y - 4.4)}V${px(y + 4.4)}` }) : svg("ellipse", { class: "tw-link", cx: 0, cy: px(y), rx: 3.3, ry: 5.2 }));

  const ticks = Array.from({ length: 60 }, (_, i) => svg("path", { class: i % 5 ? "tw-tick" : "tw-tick long", d: `M${at(i / 60, FACE - 3)}L${at(i / 60, FACE - (i % 5 ? 7 : 9))}` }));
  // The numerals stand upright, as on most watches with small seconds.
  const hours = HOURS.map((name, i) => {
    const [x, y] = at(i / 12, FACE - 20).split(" ").map(Number);
    return name ? svg("text", { class: "tw-hour", x: px(x), y: px(y + 4.2) }, name) : null;
  });
  const seconds = Array.from({ length: 12 }, (_, i) => svg("path", { class: "tw-tick", d: `M${at(i / 12, SMALL - 1.5)}L${at(i / 12, SMALL - (i % 3 ? 4 : 6))}` }));

  const gone = svg("path", { class: "tw-gone" });
  const goneSmall = svg("path", { class: "tw-gone" });
  const hour = svg("g", { class: "tw-hand tw-hours" }, svg("path", { d: "M-1.6 9L-1.6 -24L-4.4 -31L0 -43L4.4 -31L1.6 -24L1.6 9Z" }));
  const minute = svg("g", { class: "tw-hand tw-minutes" }, svg("path", { d: "M-1.7 15L-1.1 -45.4M1.1 -45.4L1.7 15M-1.4 15H1.4L1.1 -45.4H-1.1Z" }), svg("circle", { cx: 0, cy: -49.6, r: 4.3 }), svg("path", { d: "M-1.5 -54.2L0 -70.5L1.5 -54.2Z" }));
  const second = svg("g", { class: "tw-hand tw-seconds" }, svg("path", { d: `M0 6V${-SMALL + 3}` }));
  const small = svg("g", { transform: `translate(0 ${DOWN})` }, svg("circle", { class: "tw-small", r: SMALL }), goneSmall, ...seconds, second, svg("circle", { class: "tw-pin", r: 1.7 }));

  const ring = svg("circle", { class: "tw-ring", r: CASE + 3 });
  const spark = svg("circle", { class: "tw-spark", cy: -TOP, r: 4.4 });
  const swings = svg(
    "g",
    { class: "tw-swings" },
    ...links,
    svg("circle", { class: "tw-bow", cy: -110, r: 8.6 }),
    svg("rect", { class: "tw-crown", x: -8, y: -103, width: 16, height: 12, rx: 3, fill: `url(#${id})` }),
    svg("circle", { class: "tw-case", r: CASE, fill: `url(#${id})` }),
    svg("circle", { class: "tw-groove", r: CASE - 6 }),
    svg("circle", { class: "tw-face", r: FACE }),
    gone,
    ...ticks,
    ...hours,
    small,
    hour,
    minute,
    svg("circle", { class: "tw-pin", r: 3.4 }),
    svg("path", { class: "tw-glass", d: "M-58 -40A70 70 0 0 1 12 -69A84 84 0 0 0 -58 -40Z" }),
    ring,
    spark,
  );
  const root = svg("svg", { class: "tw-watch", viewBox: `-100 ${-TOP} 200 ${TOP + FOOT}`, "aria-hidden": "true" }, svg("defs", {}, silver), swings);
  return {
    root,
    swings,
    ring,
    spark,
    set(after) {
      const [minutes, rest] = [after / 60, after % 60];
      hour.setAttribute("transform", `rotate(${(minutes / 2).toFixed(4)})`);
      minute.setAttribute("transform", `rotate(${(minutes * 6).toFixed(4)})`);
      second.setAttribute("transform", `rotate(${(rest * 6).toFixed(3)})`);
      gone.setAttribute("d", slice(minutes / 60, FACE - 11));
      goneSmall.setAttribute("d", slice(rest / 60, SMALL - 1.5));
    },
  };
}
