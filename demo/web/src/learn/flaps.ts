// A row of split flaps, as on the board of a station: every letter is a
// cell of two halves, and a new one comes as the upper halves of the
// letters before it fall over the lower ones. The row has its new letters
// from the start. The flaps that turn are copies, which are gone when the
// move is over (learn/wordmoves.ts).

import { el } from "../dom.js";
import { lettersBetween } from "../viz/drum.js";
import type { WordMoves } from "./wordmoves.js";

/** How long one flap takes to fall, and how long after a cell the next one starts. */
const FLAP_MS = 118;
const NEXT_MS = 34;

export interface Flaps {
  root: HTMLElement;
  /** Shows `text` from the first cell on; `tone` is how its letters look. */
  put(text: string, tone: string): void;
  /** Turns from what is shown to `text`, starting after `delay`. */
  turn(moves: WordMoves, text: string, tone: string, delay: number): void;
}

/** A row of `n` cells. */
export function flaps(n: number, name: string): Flaps {
  const cells = Array.from({ length: n }, () => el("b", { class: "fl-cell", text: " " }));
  const root = el("span", { class: `fl-row ${name}`, style: `--cells: ${n}` }, cells);
  let toned = "";
  const put = (text: string, tone: string): void => {
    const letters = [...text];
    toned = tone;
    root.dataset.tone = tone;
    cells.forEach((cell, k) => (cell.textContent = letters[k] ?? " "));
  };
  const turn: Flaps["turn"] = (moves, text, tone, delay) => {
    const before = cells.map((cell) => cell.textContent!);
    const was = toned;
    put(text, tone);
    cells.forEach((cell, k) => {
      const now = cell.textContent!;
      // A letter that stays and looks different turns once, onto itself.
      const way = before[k] === now && was !== tone && now !== " " ? [now, now] : lettersBetween(before[k], now);
      const flips = way.length - 1;
      if (!flips) return;
      const half = (which: "top" | "low", letter: number, z: number): HTMLElement => moves.pass(cell, el("i", { class: `fl-half fl-${which}`, "data-tone": letter < flips ? was : tone, style: `z-index: ${z}`, text: way[letter] }));
      const start = delay + k * NEXT_MS;
      const end = start + flips * FLAP_MS;
      const turned = (angle: number, more: Keyframe = {}): Keyframe => ({ opacity: 1, transform: `perspective(4em) rotateX(${angle}deg)`, ...more });
      // Every lower half stays until the last flap lies on it.
      moves.animate(half("low", 0, 1), [turned(0), turned(0)], { duration: end });
      for (let j = 0; j < flips; j++) {
        const middle = start + (j + 0.5) * FLAP_MS;
        moves.animate(half("top", j, 2 * flips - j), [turned(0), turned(-90)], { delay: middle - FLAP_MS / 2, duration: FLAP_MS / 2, easing: "ease-in" });
        moves.animate(half("low", j + 1, j + 2), [turned(90, { easing: "ease-out" }), turned(0, { offset: FLAP_MS / 2 / (end - middle) }), turned(0)], { delay: middle, duration: end - middle });
      }
    });
  };
  return { root, put, turn };
}
