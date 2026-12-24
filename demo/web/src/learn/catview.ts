// The size of an index as a cat made of squares, each a number of bytes
// (viz/cat.ts). The squares the index still has are in colour. Those it
// has lost stay as a pale shape, so the picture never moves. A move
// takes the squares away one after another, from the tip of the tail,
// or brings them back in the opposite order.

import { cat } from "../viz/cat.js";
import { s as svg } from "../viz/svg.js";
import { move, type Move } from "./tween.js";

export interface CatView {
  root: SVGSVGElement;
  /** Shows the first `count` squares; the move from what shows now takes `ms`. */
  show(count: number, ms: number): void;
}

/** A move's share eased in and out. */
const ease = (t: number): number => (t < 0.5 ? 2 * t * t : 1 - (2 - 2 * t) ** 2 / 2);

/** The cat of `total` squares, `grin` of them in its grin. `label` says what it is a picture of with a number of squares in colour. */
export function catView(total: number, grin: number, label: (coloured: number) => string): CatView {
  const drawing = cat(total, grin);
  const squares = drawing.squares.map((s) => svg("rect", { class: `rc-${s.part}`, x: s.col + 0.08, y: s.row + 0.08, width: 0.84, height: 0.84, rx: 0.17 }));
  const root = svg("svg", { class: "rc-cat", viewBox: `0 0 ${drawing.cols} ${drawing.rows}`, role: "img", "aria-label": label(0) }, ...squares);
  let shown = 0;
  let moving: Move | null = null;
  const set = (count: number): void => {
    for (let i = Math.min(shown, count); i < Math.max(shown, count); i++) squares[i].classList.toggle("on", i < count);
    shown = count;
  };
  return {
    root,
    show(count, ms) {
      moving?.stop();
      root.setAttribute("aria-label", label(count));
      const from = shown;
      moving = move(count === from ? 0 : ms, (t) => set(Math.round(from + (count - from) * ease(t))), () => root.isConnected);
    },
  };
}
