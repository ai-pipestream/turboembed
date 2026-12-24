// `turbo run views`: one analysis that normalizes a text and finds its
// words, drawn as the text that was sent above the view the server
// read, with every place the two differ and each word's place in both.
// The changes play in the lower panel one kind at a time,
// a ribbon joins a word's two places, and two tables hold every number.

import { el } from "../../dom.js";
import type { AnalyzePipelineRequest, AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { AnalysisService } from "../../gen/turbo_analysis_pb.js";
import { codePoint, escaped, glyphOf, labelled } from "../../viz/charnames.js";
import { happened, hueOf, type Kind } from "../../viz/changes.js";
import { changesOf, kindsOf, story, type Change, type Focus } from "../../viz/viewstory.js";
import { analyzed } from "../analysis.js";
import { clock, readingTimes } from "../clock.js";
import { recipe } from "../contract.js";
import { rowWalk, type By } from "../rowwalk.js";
import { keepInSight } from "../readbar.js";
import { foldPick, textPick, viewDoc, viewRequest, type ViewDoc } from "../viewdoc.js";
import { viewText, type How } from "../viewtext.js";
import { cardReads, wordCard } from "../wordcard.js";

let figures = 0;

/** How long a frame stays while the figure plays, and how long a move takes. */
const FRAME_MS = 3400;
const MOVE_MS = 1100;
/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a word in either text to see where it is in the other.";

/** The order of the parts of the figure, top to bottom, by their classes. */
export const ORDER = ["vt-says-box", "vt-pair", "turbo-clock", "vt-legend", "vt-reads-box", "vt-card"] as const;

/** The most rows the table of words shows. */
export const WORD_ROWS = 60;

/** The most rows the table of changes shows. */
export const CHANGE_ROWS = 60;

/** The last row of a table cut at `rows`, for the `total` it has: `and 900 more changes`, or null when nothing is cut. */
export function andMore(total: number, rows: number, one: string, many: string): string | null {
  return total > rows ? `and ${plural(total - rows, one, many)}` : null;
}

/** The kinds' names in the key under the panels. */
export const KIND_NAMES: Record<Kind, string> = {
  invisible: "an invisible character",
  space: "white space",
  composed: "a letter and its accent",
  compatible: "a compatibility character",
  case: "a capital letter",
  other: "any other change",
};

const enc = new TextEncoder();
const bytes = (text: string): number => enc.encode(text).length;
const plural = (k: number, one: string, many: string): string => `${k} ${k === 1 ? one : many}`;

/** The normalization steps that made the view, by their ids: `turbo:normalize:chain and turbo:normalize:case-fold`. */
export function madeBy(doc: ViewDoc): string[] {
  return doc.steps.map((s) => s.annotator || s.instance);
}

/** The line above the figure. */
export function noteSays(doc: ViewDoc, changes: number): string {
  const by = madeBy(doc);
  const made = by.length ? ` made by ${by.length === 1 ? by[0] : `${by.slice(0, -1).join(", ")} and ${by[by.length - 1]}`}` : "";
  return `The server answered: ${plural(bytes(doc.source), "byte", "bytes")} sent, a view of ${plural(bytes(doc.text), "byte", "bytes")}${made}, ${plural(changes, "change", "changes")}, ${plural(doc.words.length, "word", "words")}.`;
}

/** The caption of the table of changes. */
export function changesCaption(doc: ViewDoc, changes: number): string {
  const by = madeBy(doc);
  const made = by.length ? `, made by ${by.length === 1 ? by[0] : `${by.slice(0, -1).join(", ")} and ${by[by.length - 1]}`}` : "";
  return `${plural(changes, "change", "changes")} between the text you sent (${plural(bytes(doc.source), "byte", "bytes")}) and the view (${plural(bytes(doc.text), "byte", "bytes")})${made}.`;
}

/** The caption of the table of words. */
export function wordsCaption(doc: ViewDoc): string {
  const k = doc.words.filter((w) => w.sent !== w.text).length;
  const head = `${plural(doc.words.length, "word", "words")}.`;
  if (!doc.words.length) return "No word.";
  if (k === 0) return `${head} None is written differently in the text you sent.`;
  return `${head} ${k} ${k === 1 ? "is" : "are"} written differently in the text you sent.`;
}

/** The words in the order the table lists them: those written differently first, then the rest, each in text order. */
export function wordOrder(doc: ViewDoc): number[] {
  const all = doc.words.map((_, k) => k);
  return [...all.filter((k) => doc.words[k].sent !== doc.words[k].text), ...all.filter((k) => doc.words[k].sent === doc.words[k].text)];
}

export const views = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  // The words and the normalization steps need no model.
  off: () => "",
  picks: (settings) => [textPick(settings), foldPick(settings)],
  request: (settings) => viewRequest(settings),
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer) {
    const doc = viewDoc(answer);
    const changes = changesOf(doc);
    const note = el("p", { class: "turbo-note turbo-where", text: noteSays(doc, changes.length) });
    box.replaceChildren(note, figure(doc, changes));
  },
});

/** A character as a table cell shows it: its glyph or label, and its code point. */
function chips(text: string): HTMLElement {
  if (text === "") return el("span", { class: "vt-nothing", text: "nothing" });
  return el(
    "span",
    { class: "vt-chips" },
    [...text].map((ch) => el("span", { class: "vt-chip" }, el("span", { class: labelled(ch) ? "g lab" : "g", text: glyphOf(ch) }), el("span", { class: "cp", text: codePoint(ch) }))),
  );
}

const span = (s: { start: number; end: number }): string => `${s.start}..${s.end}`;

/** A table's last row, saying how many rows it leaves out. */
const moreRow = (says: string | null, cols: number): HTMLElement | null => (says ? el("tr", { class: "vt-more" }, el("td", { colspan: String(cols), text: says })) : null);

/** The figure: the two panels, the card, the narration, the clock and the tables. */
function figure(doc: ViewDoc, changes: Change[]): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const frames = story(doc);
  const text = viewText(doc, changes);

  // The key: the kinds present, each with its hue and its name.
  const kinds = kindsOf(changes);
  const key = kinds.length
    ? el(
        "p",
        { class: "turbo-legend vt-legend" },
        kinds.map((k) => el("span", {}, el("i", { class: `vt-swatch vt-k-${k}` }), KIND_NAMES[k])),
      )
    : null;

  const card = el("div", { class: "vt-card" });
  // The narration: the frame's sentence and nothing else. Every sentence of the story stands, unseen,
  // in the same place under it, so the narration is as tall as the longest and nothing below it moves.
  const says = el("p", { class: "turbo-says vt-says", role: "status" });
  const saysBox = el("div", { class: "vt-says-box" }, says, el("div", { class: "vt-room", "aria-hidden": "true" }, frames.map((f) => el("p", { class: "turbo-says", text: f.says }))));
  // The reading line: where the word or change the reader points at or chose is, in both texts.
  // It keeps the room of the longest thing it can say, so nothing under it moves either.
  const line = el("p", { class: "turbo-pointed vt-reads", "aria-live": "off" });
  const longest = [IDLE, ...doc.words.map((_, word) => cardReads(doc, { word })), ...changes.map((c) => cardReads(doc, { mark: c.at }))].reduce((a, b) => (b.length > a.length ? b : a));
  const lineBox = el("div", { class: "vt-reads-box" }, line, el("p", { class: "turbo-pointed vt-room", "aria-hidden": "true", text: longest }));

  // The tables.
  const id = `vt-${++figures}`;
  const changeRows = new Map<number, HTMLElement>();
  const wordRows = new Map<number, HTMLElement>();
  const changeTable = el(
    "table",
    { class: "turbo-matrix vt-table", "aria-labelledby": `${id}-changes` },
    el("thead", {}, el("tr", {}, ["#", "bytes sent", "sent", "bytes in the view", "in the view", "what happened"].map((h) => el("th", { scope: "col", text: h })))),
    el(
      "tbody",
      {},
      changes.slice(0, CHANGE_ROWS).map((c, k) => {
        const tr = el(
          "tr",
          { class: `vt-k-${c.kind}` },
          el("th", { scope: "row", class: "num", text: String(k + 1) }),
          el("td", { class: "num", text: span(c.upper) }),
          el("td", {}, chips(c.sent)),
          el("td", { class: "num", text: span(c.lower) }),
          el("td", {}, chips(c.view)),
          el("td", {}, el("i", { class: `vt-swatch vt-k-${c.kind}`, title: KIND_NAMES[c.kind] }), happened(c.kind, c.sent, c.view)),
        );
        tr.dataset.hue = String(hueOf(c.kind));
        changeRows.set(c.at, tr);
        return tr;
      }),
      moreRow(andMore(changes.length, CHANGE_ROWS, "more change", "more changes"), 6),
    ),
  );
  const order = wordOrder(doc);
  const shownWords = order.slice(0, WORD_ROWS);
  const wordTable = el(
    "table",
    { class: "turbo-matrix vt-table", "aria-labelledby": `${id}-words` },
    el("thead", {}, el("tr", {}, ["word", "bytes in the view", "bytes sent", "sent as"].map((h) => el("th", { scope: "col", text: h })))),
    el(
      "tbody",
      {},
      shownWords.map((k) => {
        const w = doc.words[k];
        const tr = el("tr", {}, el("th", { scope: "row", text: w.text }), el("td", { class: "num", text: span(w.lower) }), el("td", { class: "num", text: span(w.upper) }), el("td", {}, w.sent === w.text ? "" : el("code", { text: escaped(w.sent) })));
        wordRows.set(k, tr);
        return tr;
      }),
      moreRow(andMore(order.length, WORD_ROWS, "more word", "more words"), 4),
    ),
  );
  const changesBox = changes.length ? el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The changes, one per row" }, changeTable) : null;
  const wordsBox = doc.words.length ? el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The words, one per row" }, wordTable) : null;
  const tables = el(
    "div",
    { class: "vt-tables" },
    // A caption sits above its table's scroll box, so it wraps to the page and not to the table.
    changes.length ? el("p", { class: "vt-caption", id: `${id}-changes`, text: changesCaption(doc, changes.length) }) : null,
    changesBox,
    doc.words.length ? el("p", { class: "vt-caption", id: `${id}-words`, text: wordsCaption(doc) }) : null,
    wordsBox,
  );
  // Each table is one stop: the arrow keys on its box walk its rows, as pointing at a row does. A tapped row is chosen, as a click in the texts chooses.
  const marks = [...changeRows.keys()];
  const how = (by: By): How => (by === "tap" ? "pick" : "hover");
  if (changesBox) rowWalk(changesBox, [...changeRows.values()], (i, by) => point(i === null ? null : { mark: marks[i] }, how(by)));
  if (wordsBox) rowWalk(wordsBox, shownWords.map((k) => wordRows.get(k)!), (i, by) => point(i === null ? null : { word: shownWords[i] }, how(by)));

  // The zoom card: the focused word or change, byte by byte in both texts, or the frame's own example.
  // It prints no line of its own: the narration is the one reading line.
  const zoom = wordCard(card, { reads: false });

  // What has the focus: what the pointer is over, else what the reader chose, else the frame's own.
  let at = 0;
  let picked: Focus | null = null;
  let hovered: Focus | null = null;
  const render = (): void => {
    const own = frames[at].focus;
    const reader = hovered ?? picked;
    const focus = reader ?? own;
    text.light(focus);
    const shown = reader ? { focus: reader, part: "both" as const } : frames[at].card;
    zoom.show(doc, shown.focus, shown.part);
    says.textContent = frames[at].says;
    line.textContent = reader ? cardReads(doc, reader) : IDLE;
    keepInSight(line, reader !== null);
    // The line is read aloud only for a focus reached with the keys or held with a click, never for the pointer passing.
    line.setAttribute("aria-live", hovered === null && picked !== null ? "polite" : "off");
    for (const [k, tr] of changeRows) tr.classList.toggle("lit", !!focus && "mark" in focus && focus.mark === k);
    for (const [k, tr] of wordRows) tr.classList.toggle("lit", !!focus && "word" in focus && focus.word === k);
  };

  let first = true;
  const ticker = clock(
    frames.length,
    (frame) => {
      at = frame;
      picked = null;
      text.show(frames[frame], first || reduced ? 0 : MOVE_MS);
      first = false;
      render();
    },
    { ms: FRAME_MS, times: readingTimes(frames.map((f) => f.says), FRAME_MS, MOVE_MS, 0), label: "Normalizing the text", reduced, autoplay: true },
  );
  const play = ticker.querySelector<HTMLButtonElement>(".turbo-play");
  // Play takes the story up again from where the reader left it.
  play?.addEventListener("click", () => {
    if (play.textContent === "Pause") {
      picked = null;
      render();
    }
  });

  function point(f: Focus | null, how: How): void {
    if (how === "hover") hovered = f;
    else {
      picked = f;
      hovered = null;
      // A focus the reader sets holds the story where it is.
      if (f && play?.textContent === "Pause") play.click();
    }
    render();
  }
  text.onPoint(point);

  const parts: Record<(typeof ORDER)[number], HTMLElement | null> = { "vt-says-box": saysBox, "vt-pair": text.root, "turbo-clock": ticker, "vt-legend": key, "vt-reads-box": lineBox, "vt-card": card };
  return el("div", { class: "vt-figure" }, el("div", { class: "turbo-stage vt-stage" }, ORDER.map((part) => parts[part])), tables);
}
