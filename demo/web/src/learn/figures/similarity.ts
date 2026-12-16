// The similarity matrix: the cosine between every pair of texts, as a
// table whose cells are shaded by how alike the two are. The numbers are
// the figure, so there is no second table behind it, and every cell
// reads as a sentence to a screen reader.

import { el } from "../../dom.js";
import { best, place, range, strength } from "../../heat.js";
import { short } from "../../short.js";
import { matrix } from "../../vectors.js";

/** The cell for texts `i` and `j`, as a sentence. */
export function reading(i: number, j: number, cosine: number): string {
  if (i === j) return `Text ${i + 1} with itself: ${cosine.toFixed(3)}`;
  return `Text ${i + 1} and text ${j + 1}: cosine ${cosine.toFixed(3)}`;
}

/** Draws the matrix of `vectors`, one per text of `texts`, into `box`. */
export function similarity(box: HTMLElement, texts: string[], vectors: number[][]): void {
  const sim = matrix(vectors);
  const [lo, hi] = range(sim);
  const head = el("tr", {}, el("td", {}), texts.map((_, j) => el("th", { scope: "col", text: `#${j + 1}` })));
  const rows = sim.map((row, i) => {
    const top = best(sim, i);
    const cells = row.map((x, j) =>
      el("td", {
        class: j === top ? "cell best" : "cell",
        style: `background: rgba(var(--heat), ${strength(place(x, lo, hi)).toFixed(3)})`,
        "aria-label": reading(i, j, x) + (j === top ? ", the closest to this text" : ""),
        text: x.toFixed(3),
      }),
    );
    return el("tr", {}, el("th", { scope: "row", title: texts[i], text: `#${i + 1} ${short(texts[i], 32)}` }), cells);
  });
  const dim = vectors[0]?.length ?? 0;
  box.replaceChildren(
    el("p", { class: "turbo-note", text: `${vectors.length} vectors of ${dim} numbers each. Each cell is the cosine between two of them: 1 points the same way, 0 is unrelated. Outlined: each row's closest other text.` }),
    el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "Cosine similarity between the texts" }, el("table", { class: "turbo-matrix" }, head, rows)),
  );
}
