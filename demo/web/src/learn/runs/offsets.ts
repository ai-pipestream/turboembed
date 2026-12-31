// `turbo run offsets`: one analysis that finds a text's words and gives
// their places in the unit the reader asks for, drawn against the same
// text counted in UTF-8 bytes, UTF-16 units and code points: a ladder of
// character cells with a row per unit, the words under them, and a
// cursor whose three counters run apart. Every word's place in all three
// units is a table under it.

import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService, AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { OffsetMode } from "../../gen/turbo_typed_annotations_pb.js";
import { bandRow, breaksOf, ladderCells, unitRow, UNIT_NAME } from "../../viz/ladder.js";
import { readsAt, story, wordsOf, type FoundWord } from "../../viz/offsetstory.js";
import { written } from "../../viz/cardlayout.js";
import { counts, UNITS, type Counts, type Unit } from "../../viz/units.js";
import { analyzed, annotationsOf, spanOf, typedOf } from "../analysis.js";
import { clock, readingTimes } from "../clock.js";
import { recipe, type Pick, type Settings } from "../contract.js";
import { ladder, type Counter } from "../ladder.js";
import { rowWalk } from "../rowwalk.js";
import { keepInSight } from "../readbar.js";
import { textOf, textPick, WORDS } from "../viewdoc.js";

/** The units a block may ask for, by the word its `offsets` setting uses. */
const MODES: Record<string, { mode: OffsetMode; unit: Unit; label: string }> = {
  utf16: { mode: OffsetMode.UTF16, unit: "utf16", label: "UTF-16 units" },
  utf8: { mode: OffsetMode.UTF8, unit: "utf8", label: "UTF-8 bytes" },
  "code-point": { mode: OffsetMode.CODE_POINT, unit: "codePoint", label: "code points" },
};

/** The unit a block's settings ask for: `utf16` when none is named. */
export function unitOf(settings: Settings): string {
  const asked = settings.one("offsets") ?? "utf16";
  if (!(asked in MODES)) throw new Error(`offsets is ${asked}, and it must be utf16, utf8 or code-point`);
  return asked;
}

/** The unit an answer is counted in, from its `offsets`. */
export function unitOfMode(mode: OffsetMode): Unit {
  const found = Object.values(MODES).find((m) => m.mode === mode);
  if (!found) throw new Error("the answer is counted in a unit this page does not know");
  return found.unit;
}

/** The reader's choice of unit, the lesson's own first: the page starts a choice on its first option. */
export function unitPick(settings: Settings): Pick {
  const own = settings.one("offsets") ?? "utf16";
  const keys = Object.keys(MODES);
  const order = keys.includes(own) ? [own, ...keys.filter((k) => k !== own)] : keys;
  return { kind: "choice", key: "offsets", label: "Count in", options: order.map((k) => ({ value: k, label: MODES[k].label })) };
}

/** How long a frame stays while the figure plays, and how long the cursor takes to move to it. */
const FRAME_MS = 3400;
const MOVE_MS = 1100;

export const offsets = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  // Finding words needs no model.
  off: () => "",
  picks: (settings) => [textPick(settings), unitPick(settings)],
  request: (settings) =>
    create(AnalyzePipelineRequestSchema, {
      docId: "lesson",
      text: textOf(settings),
      steps: [WORDS],
      typedResult: { view: 0, offsets: MODES[unitOf(settings)].mode },
    }),
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer) {
    const typed = typedOf(answer);
    const unit = unitOfMode(typed.offsets);
    const spans = annotationsOf(typed, "turbo:tokens").map(spanOf);
    const c = counts(typed.rawText);
    const words = wordsOf(c, unit, spans);
    if (!words) {
      box.replaceChildren(
        el("p", { class: "turbo-note turbo-where", text: noteOf(c, unit, spans.length) }),
        el("p", { class: "turbo-error", text: "The server's offsets do not fall between this text's characters as the page counts them, so only the server's numbers are shown." }),
        el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The server's spans" }, rawTable(spans, unit)),
      );
      return;
    }
    box.replaceChildren(el("p", { class: "turbo-note turbo-where", text: noteOf(c, unit, words.length) }), figure(c, words, unit));
  },
});

/** The line above the figure: the words found and how long the text is in each unit, the unit asked first. */
export function noteOf(c: Counts, unit: Unit, found: number): string {
  const total = (u: Unit): number => c[u][c[u].length - 1];
  const short = (u: Unit): string => `${total(u)} ${u === "utf8" ? "bytes" : UNIT_NAME[u].many}`;
  const others = UNITS.filter((u) => u !== unit).map(short);
  return `The server answered in ${UNIT_NAME[unit].long}: ${found} word${found === 1 ? "" : "s"} in ${total(unit)} ${UNIT_NAME[unit].long} of text (${others.join(", ")}).`;
}

/** The server's spans alone, for an answer the page cannot place on the text. */
function rawTable(spans: { start: number; end: number }[], unit: Unit): HTMLElement {
  return el(
    "table",
    { class: "turbo-matrix turbo-offsets-table" },
    el("caption", { text: `${spans.length} words, as the server counted them in ${UNIT_NAME[unit].long}.` }),
    el("tr", {}, el("th", { scope: "col", text: "word" }), el("th", { scope: "col", text: `${UNIT_NAME[unit].long} (from the server)` })),
    spans.map((s, i) => el("tr", {}, el("th", { scope: "row", text: String(i + 1) }), el("td", { class: "cell", text: `${s.start}..${s.end}` }))),
  );
}

/** The ladder with its narration, counters, clock and reading line, then the table of every word in all three units. */
function figure(c: Counts, words: FoundWord[], unit: Unit): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const frames = story(c, words, unit);
  const cells = ladderCells(c);
  const rows = [...UNITS.map((u) => unitRow(cells, u, u === unit)), bandRow("words", "words", 3, words.map((w) => ({ from: w.from, to: w.to, label: w.text })))];
  const counters: Counter[] = UNITS.map((u) => ({ key: u, name: UNIT_NAME[u].one, hue: rows[UNITS.indexOf(u)].hue, shape: rows[UNITS.indexOf(u)].shape, values: c[u], note: u === unit ? "the server counted in these" : undefined }));
  const pic = ladder(cells, rows, breaksOf(cells, words.map((w) => [w.from, w.to])), counters, "The text, one character to a cell, counted three ways", (at) => readsAt(c, words, at));
  const says = el("p", { class: "turbo-says turbo-offsets-says", role: "status" });
  const pointed = el("p", { class: "turbo-pointed" });

  // The table: one row per word, its places in each unit, the server's column marked.
  const head = (u: Unit): string => (u === unit ? `${UNIT_NAME[u].long} (from the server)` : UNIT_NAME[u].long);
  const rowsOf = words.map((w, k) => {
    const r = el(
      "tr",
      {},
      el("th", { scope: "row", text: written(w.text) }),
      UNITS.map((u) => el("td", { class: `cell${u === unit ? " asked" : ""}`, text: `${c[u][w.from]}..${c[u][w.to]}` })),
    );
    return r;
  });
  /** What pointing at word `k` does: the ladder's cursor on its first character, its row lit, the line reading that place. */
  const on = (k: number): void => {
    const w = words[k];
    pic.show(w.from, k, reduced ? 0 : 300);
    light(k);
    pointed.textContent = readsAt(c, words, w.from);
    keepInSight(pointed, true);
  };
  const light = (k: number | null): void => rowsOf.forEach((r, i) => r.classList.toggle("lit", i === k));
  const table = el(
    "table",
    { class: "turbo-matrix turbo-offsets-table" },
    el("caption", { text: `${words.length} word${words.length === 1 ? "" : "s"}. The server counted in ${UNIT_NAME[unit].long}; the other two columns are the page's count of the same places.` }),
    el("tr", {}, el("th", { scope: "col", text: "word" }), UNITS.map((u) => el("th", { scope: "col", class: u === unit ? "asked" : undefined, text: head(u) }))),
    rowsOf,
  );

  let at = 0;
  pic.onMove((place) => {
    pointed.textContent = readsAt(c, words, place);
    keepInSight(pointed, true);
    const w = words.findIndex((x) => place >= x.from && place < x.to);
    light(w >= 0 ? w : null);
  });
  const ticker = clock(
    frames.length,
    (frame) => {
      at = frame;
      const f = frames[at];
      says.textContent = f.says;
      pic.show(f.cursor, f.focus, reduced ? 0 : MOVE_MS);
      light(f.focus);
      pointed.textContent = readsAt(c, words, f.cursor);
      keepInSight(pointed, false);
    },
    { ms: FRAME_MS, times: readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS), label: "Three counts of one text", reduced, autoplay: true },
  );
  pointed.textContent = readsAt(c, words, frames[at].cursor);
  // The table is one Tab stop: the arrow keys on its box walk its words. Letting go puts the ladder back on the clock's frame; a mouse that leaves the table leaves the ladder's cursor where it is.
  const tableBox = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "Every word in the three units" }, table);
  rowWalk(tableBox, rowsOf, (k, by) => {
    if (k !== null) return on(k);
    if (by === "over") return keepInSight(pointed, false);
    const f = frames[at];
    pic.show(f.cursor, f.focus, reduced ? 0 : 300);
    light(f.focus);
    pointed.textContent = readsAt(c, words, f.cursor);
    keepInSight(pointed, false);
  });
  return el("div", { class: "turbo-offsets" }, el("div", { class: "turbo-stage" }, says, pic.root, ticker, pointed), tableBox);
}
