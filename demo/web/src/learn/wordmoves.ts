// Words that move in a figure: a word goes from one place to another, and
// the letters of its ending fall off. What moves has its last place in
// the page's layout from the start, and only the way there is animated.
// The copies that pass by are gone when a move is over or stopped.

import { el } from "../dom.js";
import { partsOf } from "../viz/stemstory.js";

/** How a word travels, and how a letter falls. */
export const TRAVEL = "cubic-bezier(0.5, 0, 0.2, 1)";
const FALL = "cubic-bezier(0.4, 0, 0.9, 0.6)";
/** The share of a move over which its pieces set off one after another. */
const SPREAD = 0.42;

/** Where the first letters of `word` are, without the padding around them. They are as high as the rest, whatever it lost and got. A phrase on several lines has them on the first. */
export function firstBox(word: Element): DOMRect {
  const range = document.createRange();
  range.selectNodeContents(word.firstElementChild ?? word);
  return range.getClientRects()[0] ?? range.getBoundingClientRect();
}

/** The word `from` in its parts on the way to `to`: the letters it keeps, the ones it loses and the ones it gets. */
export const parts = (from: string, to: string): HTMLElement[] => partsOf(from, to).map(({ kind, text }) => el("span", { class: `st-${kind}`, text }));

/** A text with each of its words in a box of its own; a stopword's is marked. `start` and `end` count UTF-16 units. */
export function wordBoxes(text: string, words: readonly { start: number; end: number; stop: boolean }[]): { root: HTMLElement; boxes: HTMLElement[] } {
  const root = el("p", { class: "st-text", dir: "auto" });
  let from = 0;
  const boxes = words.map((w, i) => {
    const box = el("span", { class: `st-w${w.stop ? " st-stop" : ""}`, "data-word": String(i), text: text.slice(w.start, w.end) });
    root.append(text.slice(from, w.start), box);
    from = w.end;
    return box;
  });
  root.append(text.slice(from));
  return { root, boxes };
}

/** When the piece `k` of `n` sets off in a move of `ms`, and how long it is on its way. */
export function turn(k: number, n: number, ms: number): { delay: number; duration: number } {
  return { delay: (ms * SPREAD * k) / Math.max(1, n - 1), duration: ms * (1 - SPREAD) };
}

export interface WordMoves {
  /** Ends every move at once and takes the passing copies away. */
  stop(): void;
  animate(what: Element, frames: Keyframe[], options: KeyframeAnimationOptions): void;
  /** Puts a copy into `box` that is there for this move only. */
  pass(box: Element, copy: HTMLElement): HTMLElement;
  /** Each piece comes from where its first letters were, one after another. With `copies` it is not seen before it sets off. */
  travel(pieces: readonly { piece: Element; was: DOMRect | undefined }[], ms: number, copies: boolean): void;
  /** The letters that `word` loses tumble down from it, `room` px at most, and those it gets drop in. `seed` makes the words fall differently. */
  fall(word: HTMLElement, delay: number, ms: number, seed: number, room: number): void;
}

export function wordMoves(): WordMoves {
  let running: Animation[] = [];
  let passing: HTMLElement[] = [];
  const stop = (): void => {
    running.forEach((a) => a.cancel());
    passing.forEach((p) => p.remove());
    [running, passing] = [[], []];
  };
  const animate: WordMoves["animate"] = (what, frames, options) => {
    const one = what.animate(frames, { fill: "backwards", ...options });
    running.push(one);
    // The last of them to end takes the copies with it. One that is stopped rejects.
    one.finished.then(() => running.every((a) => a.playState === "finished") && stop(), () => {});
  };
  const pass: WordMoves["pass"] = (box, copy) => {
    copy.setAttribute("aria-hidden", "true");
    box.append(copy);
    passing.push(copy);
    return copy;
  };
  return {
    animate,
    pass,
    stop,
    travel(pieces, ms, copies) {
      const all = pieces.map(({ piece, was }) => ({ piece, was, to: firstBox(piece), box: piece.getBoundingClientRect() }));
      all.forEach(({ piece, was, to, box }, k) => {
        if (!was) return;
        // Scaling from the box corner scales its padding too. Align the
        // first letters even when the two fonts have different heights.
        const scale = to.height ? was.height / to.height : 1;
        const x = was.left - to.left + (1 - scale) * (to.left - box.left);
        const y = was.top - to.top + (1 - scale) * (to.top - box.top);
        const back = `translate(${x}px, ${y}px) scale(${scale})`;
        animate(piece, [{ transform: back, opacity: copies ? 0 : 1 }, { opacity: 1, offset: 0.12 }, { transform: "none" }], { ...turn(k, all.length, ms), easing: TRAVEL });
      });
    },
    fall(word, delay, ms, seed, room) {
      for (const add of word.querySelectorAll(".st-add")) animate(add, [{ transform: "translateY(-0.9em)", opacity: 0 }, { transform: "none", opacity: 1 }], { duration: ms * 0.35, delay: delay + ms * 0.3, easing: "ease-out" });
      let k = 0;
      for (const cut of word.querySelectorAll<HTMLElement>(".st-cut")) {
        const copy = pass(word, el("span", { class: "st-falling" }, [...(cut.textContent ?? "")].map((letter) => el("span", { text: letter }))));
        // Match the ink in the line, including the line height of the
        // absolutely positioned copy. offsetTop rounds to whole pixels.
        copy.style.left = copy.style.top = "0";
        const from = firstBox(cut);
        const at = firstBox(copy);
        copy.style.left = `${from.left - at.left}px`;
        copy.style.top = `${from.top - at.top}px`;
        animate(cut, [{ opacity: 0 }, { opacity: 0, offset: 0.55 }, { opacity: 1 }], { duration: ms, delay });
        for (const letter of copy.children) {
          const swing = ((seed * 7 + k * 5) % 9) - 4;
          const down = Math.min(64 + ((seed * 5 + k * 11) % 30), room);
          animate(letter, [{ transform: "none", opacity: 1 }, { opacity: 1, offset: 0.6 }, { transform: `translate(${swing * 4}px, ${down}px) rotate(${swing * 26}deg)`, opacity: 0 }], { duration: ms * 0.75, delay: delay + k++ * 40, easing: FALL, fill: "both" });
        }
      }
    },
  };
}
