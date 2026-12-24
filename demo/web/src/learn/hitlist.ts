// The results of a search as a list that a figure takes from one order
// to the next: a row that stays moves to its new place, one that leaves
// fades out where it stands, and a new one comes in. A row has the
// sentence's place in the float32 search in front, on a filled mark when
// it is one of those the search should find and on an outlined one when
// it is not. A mouse at rest goes on reading the sentence it was put on,
// wherever that is in the next order (learn/rowwalk.ts).

import { el } from "../dom.js";
import type { Hit } from "../viz/recallstory.js";
import { grouped } from "../viz/scorestory.js";
import { rowWalk, type By } from "./rowwalk.js";

export interface HitList {
  root: HTMLElement;
  /** Puts `hits` in the list, their scores under the name `scored`; the move takes `ms`. */
  show(hits: readonly Hit[], scored: string, ms: number): void;
  /** Lights the row of a sentence, or none. */
  light(sentence: number | null): void;
  /** Called with the sentence of the row the reader points at or walks to, or null. */
  onPoint(tell: (sentence: number | null, by: By) => void): void;
}

const EASING = "cubic-bezier(0.65, 0, 0.35, 1)";
/** The share of a move in which the rows that leave fade out, and the share after which the new ones come in. */
const LEAVE = 0.4;
const COME = 0.35;

/** A mark with a sentence's place by float32: the same in the list, in the grid of places and in the legend. */
export const placeMark = (place: string, wanted: boolean): HTMLElement => el("span", { class: wanted ? "rc-mark" : "rc-mark rc-other", text: place });

/** A copy of the list's table with the rows that leave alone in it, to be faded out over the list. */
function leaving(table: HTMLElement, stays: readonly boolean[]): HTMLElement {
  const copy = table.cloneNode(true) as HTMLElement;
  copy.className = "rc-ghost";
  copy.setAttribute("aria-hidden", "true");
  copy.querySelectorAll<HTMLElement>("thead tr").forEach((tr) => (tr.style.visibility = "hidden"));
  copy.querySelectorAll<HTMLElement>("tbody tr").forEach((tr, k) => (tr.style.visibility = stays[k] ? "hidden" : ""));
  return copy;
}

/** The class of a row: whether its sentence is one to find, and whether the frame's search leaves it out. */
const rowClass = (hit: Hit): string => [hit.wanted ? "wanted" : "", hit.taken ? "" : "rc-out"].filter(Boolean).join(" ");

/** The list. `text` gives a sentence as the list shows it. */
export function hitList(text: (sentence: number) => string, label: string): HitList {
  const scoredEl = el("th", { scope: "col", class: "rc-score" });
  const body = el("tbody", {});
  const table = el("table", {}, el("thead", {}, el("tr", {}, el("th", { scope: "col", class: "rc-place" }, el("abbr", { title: "place by float32", text: "#" })), el("th", { scope: "col", text: "sentence" }), scoredEl)), body);
  const root = el("div", { class: "rc-list", tabindex: "0", role: "group", "aria-label": label }, table);
  let tell: (sentence: number | null, by: By) => void = () => {};
  let shown: { hit: Hit; tr: HTMLElement }[] = [];
  let ghost: HTMLElement | null = null;
  let settled = 0;
  const walk = rowWalk(root, [], (i, by) => tell(i === null ? null : shown[i].hit.sentence, by));
  return {
    root,
    show(hits, scored, ms) {
      const tops = new Map(shown.map((r) => [r.hit.sentence, r.tr.offsetTop]));
      const next = new Set(hits.map((hit) => hit.sentence));
      const stays = shown.map((r) => next.has(r.hit.sentence));
      ghost?.remove();
      ghost = ms > 0 && stays.includes(false) ? leaving(table, stays) : null;
      scoredEl.textContent = scored;
      shown = hits.map((hit) => ({
        hit,
        tr: el("tr", { class: rowClass(hit) || undefined }, el("td", { class: "rc-place" }, placeMark(grouped(hit.place), hit.wanted)), el("td", { class: "rc-text", title: text(hit.sentence) }, el("span", { text: text(hit.sentence) })), el("td", { class: "rc-score", text: hit.score })),
      }));
      body.replaceChildren(...shown.map((r) => r.tr));
      walk.moved(shown.map((r) => r.tr));
      clearTimeout(settled);
      root.classList.toggle("moving", ms > 0);
      if (!(ms > 0)) return;
      settled = window.setTimeout(() => root.classList.remove("moving"), ms);
      if (ghost) {
        const old = ghost;
        root.append(old);
        old.animate([{ opacity: 1 }, { opacity: 0 }], { duration: ms * LEAVE, fill: "forwards" }).finished.then(() => old.remove(), () => old.remove());
      }
      for (const { hit, tr } of shown) {
        const was = tops.get(hit.sentence);
        if (was === undefined) tr.animate([{ opacity: 0 }, { opacity: 0, offset: COME }, { opacity: 1 }], { duration: ms, easing: "linear" });
        else if (was !== tr.offsetTop) tr.animate([{ transform: `translateY(${was - tr.offsetTop}px)` }, { transform: "none" }], { duration: ms, easing: EASING });
      }
    },
    light(sentence) {
      for (const { hit, tr } of shown) tr.classList.toggle("lit", hit.sentence === sentence);
    },
    onPoint(f) {
      tell = f;
    },
  };
}
