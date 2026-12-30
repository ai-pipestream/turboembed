// The picture of `run stems`: a text, a search for a word in it, and the
// cards of an index. The stopwords of the text go pale, its other words
// leave it, their endings fall off, and the words with the same stem come
// together on one card. Then the search takes the same way, and lights its
// card and the words of the text that are on it.
//
// Every stage has its own place in the page's layout, and only the way
// from one to the next is animated, so the picture fits any width and
// nothing under it moves. The whole picture is one stop of the Tab key:
// Left and Right walk the words of the text.

import { el } from "../dom.js";
import { count } from "../viz/sentence.js";
import { foundIn, groupsOf, sameWord, type Frame, type Stage, type StemDoc } from "../viz/stemstory.js";
import { s as svg } from "../viz/svg.js";
import { pointIn } from "./pointing.js";
import type { By } from "./rowwalk.js";
import { TRAVEL, firstBox, parts, turn, wordBoxes, wordMoves } from "./wordmoves.js";

/** What a reader can point at: a word of the text, or a card. */
export type Focus = { word: number } | { stem: string };

export interface StemCards {
  root: HTMLElement;
  /** Shows a frame; the move into it takes `ms`. */
  show(frame: Frame, ms: number): void;
  /** Lights a word or a card with all that belongs to it, or goes back to what the frame lights. */
  light(focus: Focus | null): void;
  /** Called with what the reader points at or walks to, or null. */
  onPoint(tell: (focus: Focus | null, by: By) => void): void;
}

const ORDER: readonly Stage[] = ["text", "stopwords", "words", "cut", "cards", "search"];
/** The share of the last move after which the search is at its card, and the card and its words light. */
const ARRIVES = 0.62;
/** A card has this many lines before it gets a second column, and this many columns before it gets more lines. */
const [LINES, COLUMNS] = [5, 3];

const lens = (): SVGSVGElement => svg("svg", { class: "st-lens", viewBox: "0 0 20 20", "aria-hidden": "true" }, svg("circle", { cx: 8.5, cy: 8.5, r: 5.5 }), svg("line", { x1: 12.8, y1: 12.8, x2: 17.5, y2: 17.5 }));

export function stemCards(doc: StemDoc, label: string): StemCards {
  const groups = groupsOf(doc.words);
  const found = foundIn(doc);
  const looked = new Set(doc.asked.filter((w) => !w.stop).map((w) => w.stem));

  // The text as it was sent, each word in a box of its own.
  const { root: text, boxes: written } = wordBoxes(doc.text, doc.words);

  // The words that are left, in the order of the text, and the same words on their cards.
  const chips = new Map<number, HTMLElement>();
  const row = el("div", { class: "st-row", dir: "auto" });
  doc.words.forEach((w, i) => {
    if (w.stop) return;
    const chip = el("span", { class: "st-chip", "data-word": String(i) }, parts(w.folded, w.stem));
    chips.set(i, chip);
    row.append(chip);
  });
  const lines = new Map<number, HTMLElement>();
  const cards = new Map<string, HTMLElement>();
  const index = el("div", { class: "st-cards", dir: "auto" });
  for (const g of groups) {
    const words = g.words.map((i) => {
      const line = el("span", { class: "st-line", "data-word": String(i) }, parts(doc.words[i].folded, doc.words[i].stem));
      lines.set(i, line);
      return line;
    });
    const long = Math.min(words.length, Math.max(LINES, Math.ceil(words.length / COLUMNS)));
    const card = el("div", { class: "st-card", "data-stem": g.stem }, el("b", { class: "st-stem", text: g.stem }), el("div", { class: "st-lines", style: `--lines: ${long}` }, words));
    cards.set(g.stem, card);
    index.append(card);
  }

  // The search as it was typed, what becomes of its words, and how many words of the text it finds.
  const taken = doc.asked.map((w) => el("span", { class: `st-chip${w.stop ? " st-stop" : ""}` }, w.stop ? w.written : parts(w.folded, w.stem)));
  const asked = [el("span", { class: "st-typed", text: doc.query }), el("span", { class: "st-taken" }, taken)];
  const counted = (n: number): string => `${count(n, "word")} found`;
  const plain = el("span", { class: "st-count st-count-plain", text: counted(found.plain.length) });
  const stems = el("span", { class: "st-count st-count-stems", text: counted(found.stems.length) });
  const search = el("div", { class: "st-search" }, lens(), el("span", { class: "st-asked", dir: "auto" }, asked), el("span", { class: "st-finds" }, plain, stems));

  // For a screen reader the words are in the text, the reading line and the table: the chips and the cards say them over.
  row.setAttribute("aria-hidden", "true");
  index.setAttribute("aria-hidden", "true");
  search.setAttribute("aria-hidden", "true");
  const bench = el("div", { class: "st-bench" }, row, index);
  const root = el("div", { class: "st-picture", tabindex: "0", role: "group", "aria-label": label }, search, text, bench);

  let stage: Stage = "text";
  let focus: Focus | null = null;
  let tell: (focus: Focus | null, by: By) => void = () => {};
  const moves = wordMoves();

  const mark = (): void => {
    const last = stage === "search";
    let words = new Set<number>();
    let on = new Set<string>();
    let main: number | null = null;
    if (focus && "word" in focus) {
      main = focus.word;
      const w = doc.words[focus.word];
      words = new Set(doc.words.flatMap((o, i) => (o.stop === w.stop && (w.stop ? sameWord(o, w) : o.stem === w.stem) ? [i] : [])));
      if (!w.stop) on = new Set([w.stem]);
    } else if (focus) {
      const { stem } = focus;
      words = new Set(groups.find((g) => g.stem === stem)?.words);
      on = new Set([stem]);
    } else if (stage === "text") words = new Set(found.plain);
    else if (last) {
      words = new Set(found.stems);
      on = new Set([...looked].filter((stem) => cards.has(stem)));
    }
    root.classList.toggle("st-lit", focus !== null || last);
    written.forEach((w, i) => (w.classList.toggle("lit", words.has(i)), w.classList.toggle("main", i === main)));
    for (const [i, chip] of chips) chip.classList.toggle("lit", focus !== null && words.has(i));
    for (const [i, line] of lines) line.classList.toggle("main", i === main);
    for (const [stem, card] of cards) card.classList.toggle("lit", on.has(stem));
  };

  /** The stem of the search goes from the box to its card. */
  const send = (word: HTMLElement, stem: string, ms: number): void => {
    const card = cards.get(stem)?.firstElementChild;
    if (!card) return;
    const copy = moves.pass(root, el("span", { class: "st-sent", text: stem }));
    const [at, from, to] = [copy, word, card].map(firstBox);
    const way = (box: DOMRect) => `translate(${box.left - at.left}px, ${box.top - at.top}px)`;
    moves.animate(copy, [{ transform: way(from), opacity: 0 }, { opacity: 1, offset: 0.1 }, { opacity: 1, offset: 0.9 }, { transform: way(to), opacity: 0 }], { duration: ms * (ARRIVES - 0.3), delay: ms * 0.3, easing: TRAVEL, fill: "both" });
  };

  const show = (to: Stage, ms: number): void => {
    moves.stop();
    // Where the words are before the stage changes.
    const before = new Map<number, DOMRect>();
    if (ms > 0 && to === "words") for (const i of chips.keys()) before.set(i, firstBox(written[i]));
    if (ms > 0 && to === "cards") for (const [i, chip] of chips) before.set(i, firstBox(chip));
    stage = to;
    root.classList.toggle("st-still", !(ms > 0));
    // The card and its words light when the search gets there.
    root.style.setProperty("--wait", `${to === "search" ? Math.round(ms * ARRIVES) : 0}ms`);
    root.dataset.stage = to;
    root.dataset.past = ORDER.slice(0, ORDER.indexOf(to) + 1).join(" ");
    mark();
    if (!(ms > 0)) return;
    const from = (pieces: ReadonlyMap<number, HTMLElement>) => [...pieces].sort(([a], [b]) => a - b).map(([i, piece]) => ({ piece, was: before.get(i) }));
    if (to === "words") moves.travel(from(chips), ms, true);
    if (to === "cut") {
      [...chips].forEach(([i, chip], k) => {
        const { delay, duration } = turn(k, chips.size, ms);
        moves.fall(chip, delay, duration, i, bench.getBoundingClientRect().bottom - chip.getBoundingClientRect().bottom);
      });
    }
    if (to === "cards") {
      for (const card of cards.values()) moves.animate(card, [{ backgroundColor: "transparent", borderColor: "transparent", boxShadow: "none" }, {}], { duration: ms * 0.6, easing: "ease-out" });
      for (const card of cards.values()) for (const [part, pseudoElement] of [[card.firstElementChild, undefined], [card.lastElementChild, "::before"]] as const) moves.animate(part as Element, [{ opacity: 0 }, { opacity: 0, offset: 0.55 }, { opacity: 1 }], { duration: ms, pseudoElement });
      moves.travel(from(lines), ms * 0.9, false);
    }
    if (to === "search") {
      doc.asked.forEach((w, k) => {
        if (w.stop) return;
        moves.fall(taken[k], 0, ms * 0.55, k, Infinity);
        send(taken[k], w.stem, ms);
      });
      moves.animate(stems, [{ opacity: 0 }, { opacity: 0, offset: ARRIVES }, { opacity: 1 }], { duration: ms });
    }
  };

  const under = (e: Event): Focus | null => {
    const at = (e.target as Element | null)?.closest?.("[data-word], [data-stem]");
    if (!at || !root.contains(at)) return null;
    const stem = at.getAttribute("data-stem");
    return stem === null ? { word: Number(at.getAttribute("data-word")) } : { stem };
  };
  pointIn(root, (e) => tell(under(e), "over"), () => tell(null, "over"), (e) => tell(under(e), "tap"));

  // The keys walk the words of the text, and go on from the one last clicked or tapped.
  let walked: number | null = null;
  let clicked: number | null = null;
  root.addEventListener("click", (e) => {
    const at = under(e);
    clicked = at && "word" in at ? at.word : null;
  });
  root.addEventListener("keydown", (e) => {
    // With one of these held a key is the browser's own.
    if (e.altKey || e.ctrlKey || e.metaKey || !doc.words.length) return;
    if (e.key === "Escape" && walked !== null) {
      walked = clicked = null;
      return tell(null, "keys");
    }
    const [from, end] = [clicked ?? walked, doc.words.length - 1];
    const go: Record<string, number> = { ArrowRight: from === null ? 0 : Math.min(end, from + 1), ArrowLeft: from === null ? 0 : Math.max(0, from - 1), Home: 0, End: end };
    if (!(e.key in go)) return;
    e.preventDefault();
    walked = go[e.key];
    clicked = null;
    tell({ word: walked }, "keys");
  });
  root.addEventListener("blur", () => {
    clicked = null;
    if (walked === null) return;
    walked = null;
    tell(null, "keys");
  });

  return {
    root,
    show: (frame, ms) => show(frame.stage, ms),
    light(to) {
      if (to === null && focus === null) return;
      focus = to;
      root.style.setProperty("--wait", "0ms");
      mark();
    },
    onPoint(f) {
      tell = f;
    },
  };
}
