// The similarity matrix: the cosine between every pair of texts, as a
// table whose cells are shaded by the cosine itself, from 0 to 1, so a
// pair that is unrelated stays pale however few texts there are. The
// numbers are the figure, so there is no second table behind it, and
// every cell reads as a sentence to a screen reader.

import { el } from "../../dom.js";
import { best, place, strength } from "../../heat.js";
import { short } from "../../short.js";
import { matrix } from "../../vectors.js";

/** The cell for texts `i` and `j`, as a sentence. */
export function reading(i: number, j: number, cosine: number): string {
  if (i === j) return `Text ${i + 1} with itself: ${cosine.toFixed(3)}`;
  return `Text ${i + 1} and text ${j + 1}: cosine ${cosine.toFixed(3)}`;
}

/** How strongly a cell is shaded: by the cosine on its own scale, nothing below 0 and all of it at 1, nothing for no number. */
export function shade(cosine: number): number {
  return strength(Number.isFinite(cosine) ? place(cosine, 0, 1) : 0);
}

/** How many vectors came back and how wide they are, as a sentence. */
export function counted(vectors: number, width: number): string {
  return vectors === 1 ? `1 vector of ${width} numbers.` : `${vectors} vectors of ${width} numbers each.`;
}

/** Draws the matrix of `vectors`, one per text of `texts`, into `box`. */
export function similarity(box: HTMLElement, texts: string[], vectors: number[][]): void {
  const sim = matrix(vectors);
  // With two texts each is the other's only neighbour, and an outline would say nothing.
  const outlined = texts.length > 2;
  const head = el("tr", {}, el("td", {}), texts.map((_, j) => el("th", { scope: "col", text: `#${j + 1}` })));
  const rows = sim.map((row, i) => {
    const top = outlined ? best(sim, i) : -1;
    const cells = row.map((x, j) =>
      el("td", {
        class: j === top ? "cell best" : "cell",
        style: `background: rgba(var(--heat), ${shade(x).toFixed(3)})`,
        "aria-label": reading(i, j, x) + (j === top ? ", the closest to this text" : ""),
        text: x.toFixed(3),
      }),
    );
    return el("tr", {}, el("th", { scope: "row", title: texts[i], text: `#${i + 1} ${short(texts[i], 32)}` }), cells);
  });
  const dim = vectors[0]?.length ?? 0;
  box.replaceChildren(
    el("p", { class: "turbo-note", text: `${counted(vectors.length, dim)} Each cell compares two texts. Darker cells mean higher cosine similarity. A score of 1 means the vectors point in the same direction.${outlined ? " The outline marks the closest match in each row." : ""}` }),
    el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "Cosine similarity between the texts" }, el("table", { class: "turbo-matrix" }, head, rows)),
  );
}
