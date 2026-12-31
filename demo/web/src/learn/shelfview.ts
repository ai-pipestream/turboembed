// The list of words and the pile beside it, over the documents of
// `run drift` (viz/driftstory.ts). A frame lights what its document uses.

import { el } from "../dom.js";
import { pile, used, type DriftDoc } from "../viz/driftstory.js";

export function shelfView(doc: DriftDoc): { root: HTMLElement; show(frame: number): void; light(key: number | null): void } {
  const list = doc.list.map((w) => ({ word: w.text, chip: el("span", { class: "dr-chip", text: w.text }) }));
  const outside = pile(doc, doc.arrivals.length).map((p) => ({ ...p, chip: el("span", { class: "dr-chip dr-out", text: p.stem }) }));
  const none = el("span", { class: "dr-none", text: "nothing yet" });
  const shelf = (title: string, chips: HTMLElement[]): HTMLElement => el("div", { class: "dr-shelf" }, el("span", { class: "dr-title", text: title }), el("p", {}, chips.flatMap((c) => [c, " "])));
  const root = el("div", { class: "dr-shelves" }, shelf("On the list", list.map((w) => w.chip)), shelf("Outside", [none, ...outside.map((o) => o.chip)]));
  let at = 0;
  const lit = (i: number): void => {
    const words = used(doc, i);
    const stems = new Set(doc.arrivals[i]?.outside);
    for (const { word, chip } of list) chip.classList.toggle("on", words.has(word));
    for (const { stem, chip } of outside) chip.classList.toggle("on", stems.has(stem));
  };
  return {
    root,
    show(frame) {
      at = frame;
      for (const { first, chip } of outside) chip.classList.toggle("dr-later", first >= frame);
      none.hidden = outside.some((o) => o.first < frame);
      lit(frame - 1);
    },
    light(key) {
      lit(key ?? at - 1);
    },
  };
}
