// The stage of `run pairs`: a row for each pair of words, under a rail
// with a stop for each view. The two words of a pair stand apart, and
// when a step makes them the same bytes they slide together. A word that
// a step changes turns over in its box first.

import { el } from "../dom.js";
import { plural } from "../viz/normstory.js";
import { equalIn, pairSays, type PairDoc, type PairFrame } from "../viz/pairstory.js";
import { s } from "../viz/svg.js";
import type { How } from "./narrated.js";
import { pointIn } from "./pointing.js";
import { stepRail } from "./steprail.js";

export interface PairRows {
  root: HTMLElement;
  /** Shows frame `at`; `ms` 0 puts everything in place at once. */
  show(at: number, ms: number): void;
  /** Lights a pair, or none. */
  light(pair: number | null): void;
  /** Called with the pair the reader points at, clicks or walks to; null when the pointer leaves or Escape is pressed. */
  onPoint(tell: (pair: number | null, how: How) => void): void;
  /** Called with the frame of the stop the reader chose on the rail. */
  onStop(tell: (frame: number) => void): void;
}

/** How far into a move the new words stand in their boxes and the equal ones slide together. */
const JOIN_AT = 850;

/** One word's box: the word it shows now, and how long it is. */
interface Box {
  root: HTMLElement;
  faces: HTMLElement;
  face: HTMLElement;
  bytes: HTMLElement;
}

/** The sign between two words: two bars, with a stroke through them until the words are equal. Not every font has the character. */
const sign = (): SVGSVGElement =>
  s("svg", { viewBox: "0 0 24 24", class: "np-sign", "aria-hidden": "true" }, s("circle", { cx: 12, cy: 12, r: 11 }), s("path", { d: "M7 9.5H17M7 14.5H17" }), s("path", { d: "M15.5 5.5L8.5 18.5", class: "np-not" }));

let stages = 0;

export function pairRows(doc: PairDoc, frames: readonly PairFrame[]): PairRows {
  const n = doc.pairs.length;
  const box = (cls: string): Box => {
    const face = el("span", { class: "np-face" });
    const faces = el("span", { class: "np-faces" }, face);
    const bytes = el("span", { class: "np-bytes" });
    return { root: el("span", { class: `np-word ${cls}` }, faces, bytes), faces, face, bytes };
  };
  const rows = doc.pairs.map((p, i) => {
    const [a, b] = [box("np-a"), box("np-b")];
    const when = el("span", { class: "np-when" });
    return { pair: p, a, b, when, root: el("li", { class: "np-pair", "data-p": String(i) }, a.root, sign(), b.root, when) };
  });
  const list = el("ul", { class: "np-pairs", "aria-label": "The pairs" }, rows.map((r) => r.root));
  const panel = el("div", { class: "np-panel", role: "tabpanel", tabindex: "0", id: `np-panel-${++stages}` }, list);
  const rail = stepRail(
    doc.names.map((name, k) => ({ name, note: `${equalIn(doc, k).length} of ${n} equal`, title: k === 0 ? "The words as you sent them" : `After the step ${name}` })),
    panel,
  );
  const root = el("div", { class: "nz-stage np-stage still" }, rail.root, panel);

  let at = 0;
  let lit: number | null = null;
  let tell: (pair: number | null, how: How) => void = () => {};
  let leaving: HTMLElement[] = [];
  let due: ReturnType<typeof setTimeout> | undefined;

  const turn = (b: Box, text: string, bytes: number, still: boolean): void => {
    // What has come in is done with that: it must not come in again after a jump, nor instead of going out.
    for (const e of [b.face, b.bytes]) e.classList.remove("in");
    const size = plural(bytes, "byte", "bytes");
    if (still) b.bytes.textContent = size;
    else if (b.bytes.textContent !== size) {
      // The length comes with the word it is the length of.
      const now = el("span", { class: "np-bytes in", text: size });
      b.bytes.replaceWith(now);
      b.bytes = now;
    }
    if (b.face.textContent === text) return;
    if (still) b.face.textContent = text;
    else {
      b.face.classList.add("out");
      leaving.push(b.face);
      b.face = el("span", { class: "np-face in", text });
      b.faces.append(b.face);
    }
  };
  /** Moves the pairs that are equal together, and says how each one stands. */
  const join = (): void => {
    for (const e of leaving) e.remove();
    leaving = [];
    rows.forEach((r, i) => {
      const equal = r.pair.equalAt >= 0 && r.pair.equalAt <= at;
      r.root.classList.toggle("equal", equal);
      r.root.classList.toggle("never", !equal && at === frames.length - 1);
      r.when.textContent = pairSays(doc, i, at);
    });
  };

  const hovering = { now: null as number | null };
  const pairAt = (target: EventTarget | null): number | null => {
    const row = target instanceof Element ? target.closest<HTMLElement>("[data-p]") : null;
    return row ? Number(row.dataset.p) : null;
  };
  const hover = (pair: number | null): void => {
    if (pair === hovering.now) return;
    hovering.now = pair;
    tell(pair, "hover");
  };
  pointIn(list, (e) => hover(pairAt(e.target)), () => hover(null), null);
  list.addEventListener("click", (e) => {
    const pair = pairAt(e.target);
    if (pair !== null) tell(pair, "pick");
  });
  panel.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.preventDefault();
      return tell(null, "pick");
    }
    const back = lit === null ? 0 : lit - 1;
    const on = lit === null ? 0 : lit + 1;
    const keys: Record<string, number> = { ArrowDown: on, ArrowRight: on, ArrowUp: back, ArrowLeft: back, Home: 0, End: n - 1 };
    if (!(e.key in keys)) return;
    e.preventDefault();
    tell(Math.min(n - 1, Math.max(0, keys[e.key])), "pick");
  });

  return {
    root,
    show(next, ms) {
      at = next;
      const still = !(ms > 0);
      root.classList.toggle("still", still);
      rail.show(at);
      for (const e of leaving) e.remove();
      leaving = [];
      for (const r of rows) {
        turn(r.a, r.pair.a.texts[at], r.pair.a.bytes[at], still);
        turn(r.b, r.pair.b.texts[at], r.pair.b.bytes[at], still);
      }
      clearTimeout(due);
      if (still) {
        join();
        void root.offsetWidth;
        requestAnimationFrame(() => root.classList.remove("still"));
      } else due = setTimeout(join, JOIN_AT);
    },
    light(pair) {
      lit = pair;
      rows.forEach((r, i) => r.root.classList.toggle("lit", i === pair));
    },
    onPoint(f) {
      tell = f;
    },
    onStop(f) {
      rail.onStop((stop) => f(stop === "back" ? 0 : stop));
    },
  };
}
