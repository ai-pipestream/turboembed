// The pieces of every line of `run distill`: in a row for the teacher,
// which reads their order, and in a bag for the table, which has none.
// The pieces of the first line are lit in the others.

import { el } from "../dom.js";
import { bag, common, type DistillDoc } from "../viz/distillstory.js";

export function bagView(doc: DistillDoc): { root: HTMLElement; show(frame: number, ms: number): void; light(key: number | null): void } {
  const title = el("p", { class: "bg-title" });
  const rows = doc.pieces.map((pieces, i) => {
    const shared = common(doc, i);
    const sorted = bag(pieces);
    // The same chip stands for a piece in both frames, so it can travel from one place to the other.
    const chips = pieces.map((text) => ({ text, chip: el("span", { class: "bg-chip", text }) }));
    const left = [...chips];
    const inBag = sorted.map((text, k) => {
      const [c] = left.splice(left.findIndex((x) => x.text === text), 1);
      c.chip.classList.toggle("bg-shared", shared[k]);
      return c.chip;
    });
    return { row: el("p", { class: "bg-row" }), inOrder: chips.map((c) => c.chip), inBag };
  });
  const root = el("div", { class: "bg-view" }, title, rows.map((r) => r.row));
  return {
    root,
    show(frame, ms) {
      const chips = rows.flatMap((r) => r.inOrder);
      const was = new Map(chips.map((c) => [c, c.getBoundingClientRect()]));
      title.textContent = frame === 0 ? "In a row, for the teacher" : "In a bag, for the table";
      root.classList.toggle("bg-bags", frame > 0);
      for (const r of rows) r.row.replaceChildren(...(frame === 0 ? r.inOrder : r.inBag));
      if (ms <= 0) return;
      for (const c of chips) {
        const [from, to] = [was.get(c)!, c.getBoundingClientRect()];
        if (from.width && (from.left !== to.left || from.top !== to.top)) c.animate([{ translate: `${from.left - to.left}px ${from.top - to.top}px` }, { translate: "0 0" }], { duration: ms, easing: "ease-in-out" });
      }
    },
    light(key) {
      rows.forEach((r, i) => r.row.classList.toggle("lit", key === i));
    },
  };
}
