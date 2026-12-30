// `turbo run parse`: one analysis of an English text that finds its
// sentences and words and has a model say each word's head and the
// relation between the two. The figure shows one sentence: its words with
// their arcs, then the same words as a tree. The table has one row for
// each word. A text of more than one sentence gets a row of tabs.

import { el } from "../../dom.js";
import { AnalysisService, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { cells, headings, reads, story, treeSays } from "../../viz/depstory.js";
import type { Parse } from "../../viz/deptree.js";
import { analyzed, typedOf } from "../analysis.js";
import { recipe } from "../contract.js";
import { howOf, narrated } from "../narrated.js";
import { rowWalk } from "../rowwalk.js";
import { tabKeys } from "../tabkeys.js";
import { parserOff, parserPicks, parserRequest, treesOf } from "../treedoc.js";
import { treePicture } from "../treepicture.js";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 4200;
const MOVE_MS = 2100;

/** The most words of a sentence that the picture has room for, and the most sentences. */
export const MOST_WORDS = 32;
export const MOST_SENTENCES = 8;

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a word to see its head and the words under it.";

export const parse = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  off: parserOff,
  picks: parserPicks,
  request: parserRequest,
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer) {
    const parses = treesOf(typedOf(answer));
    if (!parses.length) throw new Error("the text has no word in it");
    if (parses.length > MOST_SENTENCES) throw new Error(`the text has ${parses.length} sentences, and this block draws at most ${MOST_SENTENCES}`);
    for (const { words } of parses) if (words.length > MOST_WORDS) throw new Error(`a sentence has ${words.length} words, and this block draws at most ${MOST_WORDS}`);
    box.replaceChildren(parses.length === 1 ? figure(parses[0]).root : tabbed(parses));
  },
});

let figures = 0;

interface Shown {
  root: HTMLElement;
  /** Goes to the last frame. */
  end(): void;
}

/** The figure of one sentence: the narration, the picture, the clock, the reading line, then the table. */
function figure(sentence: Parse): Shown {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `dp-${++figures}`;
  const { words } = sentence;
  const tagged = words.some((w) => w.tag !== "");
  const frames = story(sentence);
  const view = treePicture(sentence);

  const rowEls = words.map((_, i) => {
    const [number, word, ...rest] = cells(sentence, i, tagged);
    return el("tr", {}, el("td", { class: "num", text: number }), el("th", { scope: "row", text: word }), rest.map((text) => el("td", { text })));
  });
  const table = el("table", { class: "turbo-matrix vt-table dp-table", "aria-labelledby": `${id}-t` }, el("thead", {}, el("tr", {}, headings(tagged).map((h) => el("th", { scope: "col", text: h })))), el("tbody", {}, rowEls));
  const tableBox = el("div", { class: "turbo-scroll st-scroll", tabindex: "0", role: "group", "aria-label": "The words, one per row" }, table);

  const told = narrated<number>(
    {
      frames,
      later: [treeSays(false)],
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "From the words to the tree",
      idle: IDLE,
      readings: words.map((_, i) => reads(sentence, i)),
      reads: (i) => reads(sentence, i),
      show: (frame, ms) => view.show(frames[frame], ms),
      light(i) {
        view.light(i);
        rowEls.forEach((tr, row) => tr.classList.toggle("lit", row === i));
      },
    },
    reduced,
  );
  view.onPoint((i, by) => told.point(i, howOf(by)));
  view.onTurn((row) => {
    for (const f of frames) if (f.stage === "tree") f.says = treeSays(row);
    told.again();
  });
  rowWalk(tableBox, rowEls, (row, by) => told.point(row, howOf(by)));

  const root = el(
    "div",
    { class: "dp-figure" },
    el("div", { class: "turbo-stage dp-stage" }, told.says, view.root, told.clock, told.line),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id: `${id}-t`, text: "Each word with its head and its relation." }), tableBox),
  );
  return { root, end: () => told.seek(frames.length - 1) };
}

/** A tab for each sentence. A sentence that the reader turns to shows its tree at once, to compare it with the one before. */
function tabbed(parses: readonly Parse[]): HTMLElement {
  const id = `dp-tabs-${++figures}`;
  const panel = el("div", { role: "tabpanel", id: `${id}-panel` });
  const name = ({ text, start, end }: Parse): string => text.slice(start, end).trim().replace(/\s+/g, " ");
  const tabs = parses.map((p, k) => el("button", { type: "button", role: "tab", class: "dp-tab", id: `${id}-${k}`, "aria-controls": panel.id, text: name(p) }));
  const row = el("div", { class: "dp-tabs", role: "tablist", "aria-label": "The sentences" }, tabs);
  let chosen = -1;
  const choose = (at: number, turned: boolean): void => {
    if (at === chosen) return;
    chosen = at;
    tabs.forEach((t, k) => {
      t.setAttribute("aria-selected", k === at ? "true" : "false");
      t.tabIndex = k === at ? 0 : -1;
    });
    panel.setAttribute("aria-labelledby", tabs[at].id);
    const shown = figure(parses[at]);
    panel.replaceChildren(shown.root);
    if (turned) shown.end();
  };
  tabs.forEach((t, k) => t.addEventListener("click", () => choose(k, true)));
  tabKeys(row, tabs, (k) => choose(k, true));
  choose(0, false);
  return el("div", {}, row, panel);
}
