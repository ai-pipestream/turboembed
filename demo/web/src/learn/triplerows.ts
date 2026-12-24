// The picture of `run triples`: a text, and under it a table with three
// columns, who, did and what. The verbs go out of the text into the
// middle column, a row for each. Then the phrases that hang from them go
// to their columns, and in a passive sentence the two change sides on
// the way. A phrase is marked in the text in the colour of its column.
//
// Every row has its place from the start, so nothing moves but the
// words. The picture is one stop of the Tab key, and Up and Down walk
// its rows.

import { el } from "../dom.js";
import { phraseAt, rowOf, type Frame, type Stage, type Triple } from "../viz/triplestory.js";
import type { Parse } from "../viz/deptree.js";
import { pictureWalk } from "./picturewalk.js";
import { walkKey, type By } from "./rowwalk.js";
import { firstBox, wordMoves } from "./wordmoves.js";

export interface TripleRows {
  root: HTMLElement;
  /** Shows a frame; the move into it takes `ms`. */
  show(frame: Frame, ms: number): void;
  /** Lights a row and its words in the text, or goes back to what the frame lights. */
  light(row: number | null): void;
  /** Called with the row the reader points at or walks to, or null. */
  onPoint(tell: (row: number | null, by: By) => void): void;
}

const ORDER: readonly Stage[] = ["text", "verbs", "own", "shared", "passive", "ask"];
const PARTS = ["who", "verb", "what"] as const;
type Part = (typeof PARTS)[number];

export function tripleRows(parses: readonly Parse[], triples: readonly Triple[], label: string): TripleRows {
  const all = parses.flatMap((p) => p.words);
  /** The number in the whole text of the first word of each sentence. */
  const first = parses.map((_, k) => parses.slice(0, k).reduce((sum, p) => sum + p.words.length, 0));
  /** The words of a row's part, by their numbers in the whole text. */
  const wordsOf = (t: Triple, part: Part): number[] => (part === "verb" ? [t.verb] : phraseAt(parses[t.sentence].words, t[part])).map((i) => first[t.sentence] + i);

  // The text: a box for each word, and one for what is between two words, so that a phrase is marked in one piece.
  const whole = parses[0].text;
  const boxes = all.map((w, i) => el("span", { class: "svo-w", "data-word": String(i), text: whole.slice(w.start, w.end) }));
  const gaps = all.map((w, i) => el("span", { class: "svo-w", "data-gap": String(i), text: whole.slice(w.end, all[i + 1]?.start) }));
  const text = el("p", { class: "st-text", dir: "auto" }, whole.slice(0, all[0].start), boxes.map((b, i) => [b, gaps[i]]));

  const cells = triples.map((t) => {
    const row = rowOf(parses, t);
    const cell = (p: Part): HTMLElement => el("span", { class: `svo-cell svo-${p}` }, el("span", { text: row[p] }));
    return { who: cell("who"), verb: cell("verb"), what: cell("what") };
  });
  const rows = cells.map((c, k) => el("div", { class: `svo-row svo-${triples[k].how}`, "data-row": String(k) }, c.who, c.verb, c.what));
  // For a screen reader the rows are in the table under the picture.
  const table = el("div", { class: "svo-table", "aria-hidden": "true" }, el("div", { class: "svo-row svo-heads" }, ["who", "did", "what"].map((h) => el("span", { text: h }))), rows);
  const root = el("div", { class: "svo-picture", tabindex: "0", role: "group", "aria-label": label }, text, table);

  let frame: Frame = { stage: "text", rows: [], says: [] };
  let at: number | null = null;
  let tell: (row: number | null, by: By) => void = () => {};
  const moves = wordMoves();
  const past = (stage: Stage): boolean => ORDER.indexOf(stage) <= ORDER.indexOf(frame.stage);

  const mark = (): void => {
    const lit = at !== null ? [at] : frame.stage === "ask" ? frame.rows : [];
    root.classList.toggle("svo-lit", lit.length > 0);
    rows.forEach((r, k) => r.classList.toggle("lit", lit.includes(k)));
    for (const b of [...boxes, ...gaps]) {
      b.removeAttribute("data-part");
      b.classList.remove("lit");
    }
    triples.forEach((t, k) => {
      for (const part of PARTS) {
        if (!past(part === "verb" ? "verbs" : t.how)) continue;
        const its = wordsOf(t, part);
        its.forEach((i, j) => {
          for (const b of its[j + 1] === i + 1 ? [boxes[i], gaps[i]] : [boxes[i]]) {
            // A subject that two verbs share is marked once, and a verb inside a phrase stays a verb.
            if (part === "verb" || !b.hasAttribute("data-part")) b.dataset.part = part;
            if (lit.includes(k)) b.classList.add("lit");
          }
        });
      }
    });
  };

  const under = (e: Event): number | null => {
    const node = (e.target as Element | null)?.closest?.("[data-row], [data-word], [data-gap]");
    if (!node || !root.contains(node)) return null;
    if (node.hasAttribute("data-row")) return Number(node.getAttribute("data-row"));
    // What is between two words of a row belongs to it too.
    const gap = node.getAttribute("data-gap");
    const on = gap === null ? [Number(node.getAttribute("data-word"))] : [Number(gap), Number(gap) + 1];
    const its = triples.findIndex((t) => on.every((i) => PARTS.some((p) => wordsOf(t, p).includes(i))));
    return its < 0 ? null : its;
  };
  pictureWalk(root, under, (from, key) => walkKey(rows.length, from, key), (to, by) => tell(to, by));

  return {
    root,
    show(to, ms) {
      moves.stop();
      frame = to;
      root.classList.toggle("svo-still", !(ms > 0));
      root.dataset.stage = to.stage;
      root.dataset.past = ORDER.slice(0, ORDER.indexOf(to.stage) + 1).join(" ");
      mark();
      if (!(ms > 0) || to.stage === "text" || to.stage === "ask") return;
      // The two phrases of a row set off together, those of the last row first. They have the longest way, and so the words hardly ever cover each other.
      const parts: readonly Part[] = to.stage === "verbs" ? ["verb"] : ["who", "what"];
      for (const p of parts) moves.travel([...to.rows].reverse().map((k) => ({ piece: cells[k][p].firstElementChild as Element, was: firstBox(boxes[wordsOf(triples[k], p)[0]]) })), ms, true);
    },
    light(to) {
      if (to === at) return;
      at = to;
      mark();
    },
    onPoint(f) {
      tell = f;
    },
  };
}
