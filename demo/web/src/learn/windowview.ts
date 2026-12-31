// The picture of `run pooled`: the pieces of a text in a box for each
// chunk, then in one window, then cut, with the average of each chunk
// under it. The boxes stay where they are, and only their borders, their
// averages and what is lit change, so nothing under the picture moves.

import { el } from "../dom.js";
import type { PooledDoc, WindowFrame } from "../viz/pooledstory.js";
import { pictureWalk } from "./picturewalk.js";
import type { By } from "./rowwalk.js";

export interface WindowView {
  root: HTMLElement;
  show(frame: WindowFrame): void;
  /** Lights these chunks, or none. */
  light(chunks: readonly number[]): void;
  /** Called with the chunk the reader points at or walks to, or null. */
  onPoint(tell: (chunk: number | null, by: By) => void): void;
}

export function windowView(doc: PooledDoc): WindowView {
  const chunks = doc.chunks.map((c, i) =>
    el(
      "div",
      { class: "pw-chunk", "data-chunk": String(i) },
      el("b", { class: "pw-number", text: String(i + 1) }),
      el("span", { class: "pw-pieces" }, c.pieces.map((p) => el("i", { text: p }))),
      el("span", { class: "pw-average", "aria-hidden": "true" }, "average"),
    ),
  );
  const root = el("div", { class: "pw-window", tabindex: "0", role: "group", "aria-label": "The pieces of the text, chunk by chunk" }, chunks);
  let tell: (chunk: number | null, by: By) => void = () => {};
  const under = (e: Event): number | null => {
    const at = (e.target as Element | null)?.closest?.("[data-chunk]");
    return at && root.contains(at) ? Number(at.getAttribute("data-chunk")) : null;
  };
  const last = chunks.length - 1;
  pictureWalk<number>(root, under, (from, key) => {
    if (key === "Escape") return from === null ? undefined : null;
    const go: Record<string, number> = { ArrowRight: from === null ? 0 : Math.min(last, from + 1), ArrowLeft: from === null ? 0 : Math.max(0, from - 1), Home: 0, End: last };
    return go[key];
  }, (chunk, by) => tell(chunk, by));
  return {
    root,
    show(frame) {
      root.dataset.stage = frame.stage;
    },
    light(lit) {
      chunks.forEach((c, i) => c.classList.toggle("paired", lit.includes(i)));
    },
    onPoint(f) {
      tell = f;
    },
  };
}
