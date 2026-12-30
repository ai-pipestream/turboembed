// The picture of `run lemmas`: the words of a text that are not
// stopwords, one on a row, with their stems at the left and their lemmas
// at the right. A line goes from each word to its stem and to its lemma,
// so words that share one are seen to run together there.
//
// The words lose their endings on the way to the left, are read in their
// sentences, and turn into their lemmas on the way to the right. Every
// part has its place from the start. The picture is one stop of the Tab
// key: Up and Down walk the words, Left goes to the stem of one and
// Right to its lemma.

import { el } from "../dom.js";
import { litOf, shortOf, type Focus, type Frame, type Knot, type Lanes, type LemmaDoc } from "../viz/lemmastory.js";
import { n as px, s as svg } from "../viz/svg.js";
import { pointIn } from "./pointing.js";
import type { By } from "./rowwalk.js";
import { TRAVEL, firstBox, parts, turn, wordBoxes, wordMoves } from "./wordmoves.js";

export interface LemmaLanes {
  root: HTMLElement;
  /** Shows a frame; the move into it takes `ms`. */
  show(frame: Frame, ms: number): void;
  /** Lights what is pointed at and all it is joined to, or goes back to what the frame lights. */
  light(focus: Focus | null): void;
  /** Called with what the reader points at or walks to, or null. */
  onPoint(tell: (focus: Focus | null, by: By) => void): void;
}

const ORDER: readonly Frame["stage"][] = ["words", "stems", "tags", "lemmas"];
type Side = "stem" | "lemma";
const SIDES: readonly Side[] = ["stem", "lemma"];
/** The share of its move over which the model is seen to read the text, a word after the other. */
const READING = 0.7;

export function lemmaLanes(doc: LemmaDoc, lanes: Lanes, label: string): LemmaLanes {
  const { rows } = lanes;
  const { root: text, boxes } = wordBoxes(doc.text, doc.words);
  /** The number in the text of each row's word. */
  const inText = doc.words.flatMap((w, i) => (w.stop ? [] : [i]));

  const words = rows.map((w, row) => el("span", { class: "lm-word", "data-row": String(row), style: `--at: ${row}` }, el("span", { class: "lm-name", text: w.written }), el("i", { class: "lm-tag", text: shortOf(w.tag) })));
  const knotEl = (side: Side) => (k: Knot, i: number) => el("span", { class: `lm-knot lm-${side}`, [`data-${side}`]: String(i), style: `--at: ${px(k.at)}` }, el("b", { text: k.name }));
  const all = { stem: lanes.stems, lemma: lanes.lemmas };
  const knots = { stem: lanes.stems.map(knotEl("stem")), lemma: lanes.lemmas.map(knotEl("lemma")) };
  const line = (side: Side) => () => svg("path", { class: `lm-line lm-to-${side}`, pathLength: 1 });
  const lines = { stem: rows.map(line("stem")), lemma: rows.map(line("lemma")) };
  const drawn = svg("svg", { class: "lm-lines", "aria-hidden": "true" }, ...lines.stem, ...lines.lemma);
  const field = el("div", { class: "lm-field", style: `--rows: ${rows.length}` }, drawn, knots.stem, words, knots.lemma);
  // For a screen reader the words are in the text, the reading line and the table.
  const bench = el("div", { class: "lm-bench", "aria-hidden": "true" }, el("div", { class: "lm-heads" }, el("span", { text: "stem" }), el("span", { text: "word" }), el("span", { text: "lemma" })), field);
  const root = el("div", { class: "st-picture lm-picture", tabindex: "0", role: "group", "aria-label": label }, text, bench);

  /** The number of the stem or the lemma that `row` has. */
  const knotOf = (side: Side, row: number): number => all[side].findIndex((k) => k.rows.includes(row));

  // The lines go from the edge of a word to the edge of its stem or lemma, wherever the widths of the letters put them.
  const place = (): void => {
    if (!field.clientWidth) return;
    drawn.setAttribute("viewBox", `0 0 ${field.clientWidth} ${field.clientHeight}`);
    const middle = (e: HTMLElement): number => e.offsetTop + e.offsetHeight / 2;
    for (const side of SIDES) {
      lines[side].forEach((path, row) => {
        const [word, knot] = [words[row], knots[side][knotOf(side, row)]];
        const from = side === "stem" ? word.offsetLeft - 3 : word.offsetLeft + word.offsetWidth + 3;
        const to = side === "stem" ? knot.offsetLeft + knot.offsetWidth : knot.offsetLeft;
        const [y0, y1, half] = [px(middle(word)), px(middle(knot)), px((from + to) / 2)];
        path.setAttribute("d", `M${px(from)} ${y0}C${half} ${y0} ${half} ${y1} ${px(to)} ${y1}`);
      });
    }
  };
  new ResizeObserver(place).observe(field);

  let frame: Frame = { stage: "words", focus: null, says: [] };
  let focus: Focus | null = null;
  let tell: (focus: Focus | null, by: By) => void = () => {};
  const moves = wordMoves();

  const mark = (): void => {
    const at = focus ?? frame.focus;
    const lit = litOf(lanes, at);
    const main = at && "row" in at ? at.row : null;
    root.classList.toggle("st-lit", at !== null);
    words.forEach((w, row) => {
      const on = lit.stem.has(row) || lit.lemma.has(row);
      w.classList.toggle("lit", on);
      w.classList.toggle("main", row === main);
      boxes[inText[row]].classList.toggle("lit", on);
      boxes[inText[row]].classList.toggle("main", row === main);
    });
    for (const side of SIDES) {
      lines[side].forEach((l, row) => l.classList.toggle("lit", lit[side].has(row)));
      knots[side].forEach((k, i) => k.classList.toggle("lit", all[side][i].rows.some((row) => lit[side].has(row))));
    }
  };

  /** Every word goes to its stem or its lemma, and its letters change on the way. */
  const send = (side: Side, ms: number): void => {
    rows.forEach((w, row) => {
      const { delay, duration } = turn(row, rows.length, ms);
      const knot = knotOf(side, row);
      const copy = moves.pass(field, el("span", { class: "lm-copy" }, parts(w.written, w[side])));
      const [at, from, to] = [copy, words[row], knots[side][knot]].map(firstBox);
      const room = field.getBoundingClientRect().bottom - to.bottom;
      const way = (box: DOMRect): string => `translate(${box.left - at.left}px, ${box.top - at.top}px)`;
      moves.animate(copy, [{ transform: way(from), opacity: 0 }, { opacity: 1, offset: 0.08 }, { opacity: 1, offset: 0.85 }, { transform: way(to), opacity: 0 }], { delay, duration, easing: TRAVEL, fill: "both" });
      moves.fall(copy, delay, duration * 0.9, row, room);
      moves.animate(lines[side][row], [{ strokeDasharray: "1 1", strokeDashoffset: 1 }, { strokeDasharray: "1 1", strokeDashoffset: 0 }], { delay, duration, easing: TRAVEL });
      if (all[side][knot].rows[0] === row) moves.animate(knots[side][knot], [{ opacity: 0 }, { opacity: 0, offset: 0.75 }, { opacity: 1 }], { delay, duration });
    });
  };

  /** The model reads the text a word after the other, stopwords too, and each word gets its part of speech. */
  const read = (ms: number): void => {
    const step = (ms * READING) / Math.max(1, boxes.length);
    boxes.forEach((box, i) => moves.animate(box, [{ backgroundColor: "transparent" }, { backgroundColor: "color-mix(in srgb, var(--hue-4) 45%, transparent)", offset: 0.25 }, { backgroundColor: "transparent" }], { delay: i * step, duration: ms * (1 - READING) }));
    words.forEach((w, row) => moves.animate(w.lastElementChild as Element, [{ opacity: 0, transform: "scale(0.4)" }, { opacity: 1, transform: "scale(1.25)", offset: 0.6 }, { opacity: 1, transform: "none" }], { delay: inText[row] * step + 60, duration: ms * (1 - READING) }));
  };

  const under = (e: Event): Focus | null => {
    const at = (e.target as Element | null)?.closest?.("[data-word], [data-row], [data-stem], [data-lemma]");
    if (!at || !root.contains(at)) return null;
    const of = (name: string): number | null => (at.hasAttribute(name) ? Number(at.getAttribute(name)) : null);
    const [word, row, stem, lemma] = [of("data-word"), of("data-row"), of("data-stem"), of("data-lemma")];
    if (stem !== null) return { stem };
    if (lemma !== null) return { lemma };
    const its = row ?? inText.indexOf(word ?? -1);
    return its < 0 ? null : { row: its };
  };
  pointIn(root, (e) => tell(under(e), "over"), () => tell(null, "over"), (e) => tell(under(e), "tap"));

  // The keys walk the rows, and from a row to its stem and its lemma. They go on from what was last clicked or tapped.
  type At = { row: number; side: Side | null };
  let walked: At | null = null;
  let clicked: At | null = null;
  root.addEventListener("click", (e) => {
    const at = under(e);
    if (!at) clicked = null;
    else if ("row" in at) clicked = { row: at.row, side: null };
    else clicked = "stem" in at ? { row: lanes.stems[at.stem].rows[0], side: "stem" } : { row: lanes.lemmas[at.lemma].rows[0], side: "lemma" };
  });
  root.addEventListener("keydown", (e) => {
    // With one of these held a key is the browser's own.
    if (e.altKey || e.ctrlKey || e.metaKey || !rows.length) return;
    if (e.key === "Escape" && walked) {
      walked = clicked = null;
      return tell(null, "keys");
    }
    const [from, last] = [clicked ?? walked, rows.length - 1];
    const { row, side } = from ?? { row: 0, side: null };
    const to = (at: number): At => ({ row: Math.min(last, Math.max(0, at)), side: null });
    const go: Record<string, () => At> = {
      ArrowDown: () => (from ? to(row + 1) : to(0)),
      ArrowUp: () => (from ? to(row - 1) : to(0)),
      ArrowLeft: () => (from ? { row, side: side === "lemma" ? null : "stem" } : to(0)),
      ArrowRight: () => (from ? { row, side: side === "stem" ? null : "lemma" } : to(0)),
      Home: () => to(0),
      End: () => to(last),
    };
    if (!(e.key in go)) return;
    e.preventDefault();
    walked = go[e.key]();
    clicked = null;
    if (!walked.side) tell({ row: walked.row }, "keys");
    else tell(walked.side === "stem" ? { stem: knotOf("stem", walked.row) } : { lemma: knotOf("lemma", walked.row) }, "keys");
  });
  root.addEventListener("blur", () => {
    clicked = null;
    if (!walked) return;
    walked = null;
    tell(null, "keys");
  });

  return {
    root,
    show(to, ms) {
      moves.stop();
      const before = frame.stage;
      frame = to;
      root.classList.toggle("st-still", !(ms > 0));
      root.dataset.stage = to.stage;
      root.dataset.past = ORDER.slice(0, ORDER.indexOf(to.stage) + 1).join(" ");
      mark();
      if (!(ms > 0)) return;
      place();
      if (to.stage === "stems" && before !== "stems") send("stem", ms);
      if (to.stage === "tags") read(ms);
      if (to.stage === "lemmas" && before !== "lemmas") send("lemma", ms);
    },
    light(to) {
      if (to === null && focus === null) return;
      focus = to;
      mark();
    },
    onPoint(f) {
      tell = f;
    },
  };
}
