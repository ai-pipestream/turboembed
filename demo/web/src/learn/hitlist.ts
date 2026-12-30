// The results of a search as a list that a figure takes from one order
// to the next (learn/listmoves.ts). A row has the sentence's place in the
// float32 search in front, on a filled mark when it is one of those the
// search should find and on an outlined one when it is not. A mouse at
// rest goes on reading the sentence it was put on, wherever that is in
// the next order (learn/rowwalk.ts).

import { el } from "../dom.js";
import type { Hit } from "../viz/recallstory.js";
import { grouped } from "../viz/scorestory.js";
import { listMoves } from "./listmoves.js";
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

/** A mark with a sentence's place by float32: the same in the list, in the grid of places and in the legend. */
export const placeMark = (place: string, wanted: boolean): HTMLElement => el("span", { class: wanted ? "rc-mark" : "rc-mark rc-other", text: place });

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
  const put = listMoves(root, table, body);
  const walk = rowWalk(root, [], (i, by) => tell(i === null ? null : shown[i].hit.sentence, by));
  return {
    root,
    show(hits, scored, ms) {
      scoredEl.textContent = scored;
      shown = hits.map((hit) => ({
        hit,
        tr: el("tr", { class: rowClass(hit) || undefined }, el("td", { class: "rc-place" }, placeMark(grouped(hit.place), hit.wanted)), el("td", { class: "rc-text", title: text(hit.sentence) }, el("span", { text: text(hit.sentence) })), el("td", { class: "rc-score", text: hit.score })),
      }));
      put(shown.map(({ hit, tr }) => ({ key: hit.sentence, tr })), ms);
      walk.moved(shown.map((r) => r.tr));
    },
    light(sentence) {
      for (const { hit, tr } of shown) tr.classList.toggle("lit", hit.sentence === sentence);
    },
    onPoint(f) {
      tell = f;
    },
  };
}
