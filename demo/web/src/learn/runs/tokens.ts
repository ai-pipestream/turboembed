// `turbo run tokens`: one analysis that splits a text three ways, into
// sentences, into words and into the subwords a model reads, drawn as
// three rows under the text that come in one after the other, with
// a close-up of one word and two tables of every number.

import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService, AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent, type CapabilitiesResponse } from "../../gen/turbo_analysis_pb.js";
import { OffsetMode, type TypedAnnotation, type TypedDocumentResult } from "../../gen/turbo_typed_annotations_pb.js";
import { analyzed, annotationsOf, typedOf } from "../analysis.js";
import { clock, readingTimes } from "../clock.js";
import { closeUp, factsOf, ISOLATE, noteOf, PICTURE_MOST, plain, sentenceTable, story, subwordsOf, wordReads, wordTable, wrapReads, type Facts, type TokenDoc } from "../../viz/tokenstory.js";
import { tokenRows, type How } from "../tokenrows.js";
import { recipe, type Context, type Pick, type Settings } from "../contract.js";
import { where } from "../devices.js";
import { rowWalk } from "../rowwalk.js";
import { keepInSight } from "../readbar.js";
import { textOf, WORDS } from "../viewdoc.js";

/** The step that finds the sentences, and the step that splits the text into a model's subwords. */
export const SENTENCES = "turbo-sentdetect:rules";
export const PIECES = "turbo:subwords";

/** The served embedding models, in the server's order: the subwords are those of one of them. */
function models(served: CapabilitiesResponse | null): string[] {
  return (served?.bundles ?? []).filter((b) => b.task === "TASK_EMBED").map((b) => b.name);
}

/** The model a block's subwords come from: the one it names, else the first served. */
export function modelOf(settings: Settings, ctx: Context): string {
  return settings.one("model") ?? models(ctx.served)[0] ?? "";
}

/** The reader's choice of model, the block's own first: the page starts a choice on its first option. */
export function modelPick(settings: Settings, ctx: Context): Pick {
  const served = models(ctx.served);
  const own = settings.one("model");
  const order = own && served.includes(own) ? [own, ...served.filter((m) => m !== own)] : served;
  return { kind: "choice", key: "model", label: "Model", options: order.map((name) => ({ value: name, label: [name, where(ctx.served, name)].filter(Boolean).join(" on ") })) };
}

export const tokens = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  off(settings, ctx) {
    const [want, served] = [settings.one("model"), models(ctx.served)];
    if (!ctx.served) return "";
    if (want && !served.includes(want)) return `The server does not serve the embedding model ${want}. Load it in the workbench's Models tab.`;
    return served.length ? "" : "No embedding model is loaded. Install and load one in the workbench's Models tab.";
  },
  picks: (settings, ctx) => [{ kind: "lines", key: "text", label: "The text", values: settings.all("text"), whole: true }, modelPick(settings, ctx)],
  request: (settings, ctx) =>
    create(AnalyzePipelineRequestSchema, {
      docId: "lesson",
      text: textOf(settings),
      steps: [SENTENCES, WORDS, PIECES],
      model: modelOf(settings, ctx),
      typedResult: { view: 0, offsets: OffsetMode.UTF8 },
    }),
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer, request) {
    const doc = tokenDoc(answer, request.model);
    box.replaceChildren(el("p", { class: "turbo-note turbo-where", text: noteOf(doc) }), figure(doc));
  },
});

/** How long a frame stays while the figure plays, and how long a row takes to be cut in. */
const FRAME_MS = 3400;
const CUT_MS = 900;

/** The model the pieces are those of: the answer's own record of it, else the model the request named. */
export function modelName(typed: TypedDocumentResult, asked: string): string {
  const refs = typed.layers.find((l) => l.id === PIECES)?.modelRefs ?? [];
  const found = typed.models.find((m) => refs.includes(m.modelRef) && m.bundle?.id) ?? typed.models.find((m) => m.annotator === PIECES && m.bundle?.id);
  const id = found?.bundle?.id ?? "";
  return id ? id.slice(id.lastIndexOf("/") + 1) : asked;
}

/** The answer in the lesson's terms: the text, its sentences, words and pieces, and the model. */
export function tokenDoc(answer: AnalyzeProgressiveEvent, asked: string): TokenDoc {
  const typed = typedOf(answer);
  const size = new TextEncoder().encode(typed.rawText).length;
  const span = (a: TypedAnnotation): { start: number; end: number } => {
    const s = a.spans[0];
    if (!s) throw new Error("the server sent a mark with no span");
    if (!(s.start <= s.end && s.end <= size)) throw new Error(`the server sent a span, ${s.start} to ${s.end}, that is not inside the ${size} bytes of the text`);
    return { start: s.start, end: s.end };
  };
  return {
    text: typed.rawText,
    model: modelName(typed, asked),
    sentences: annotationsOf(typed, "turbo:sentences").map(span),
    words: annotationsOf(typed, "turbo:tokens").map((a) => ({ span: span(a), sentence: a.value.case === "token" ? a.value.value.sentenceIndex : undefined })),
    pieces: annotationsOf(typed, "turbo:subwords").map((a) => ({ span: span(a), id: a.value.case === "subword" ? a.value.value.vocabId : 0, word: a.value.case === "subword" ? a.value.value.tokenIndex : undefined })),
  };
}

/** What the figure says as nodes: each run of the reader's own text in a `bdi`, so a right-to-left run keeps its place in the sentence. */
function said(text: string): (string | HTMLElement)[] {
  const out: (string | HTMLElement)[] = [];
  let rest = text;
  for (let at = rest.indexOf(ISOLATE.open); at >= 0; at = rest.indexOf(ISOLATE.open)) {
    const end = rest.indexOf(ISOLATE.close, at);
    if (end < 0) break;
    if (at > 0) out.push(rest.slice(0, at));
    out.push(el("bdi", { text: rest.slice(at + 1, end) }));
    rest = rest.slice(end + 1);
  }
  if (rest) out.push(plain(rest));
  return out;
}

/** The cell of a word's subwords. A long list goes on in a new line, between two subwords and never between a subword and its id. */
function listed(subwords: string[]): HTMLElement {
  if (!subwords.length) return el("td", { class: "vt-nothing", text: "none" });
  return el("td", { class: "tk-list" }, subwords.flatMap((s, i) => (i < subwords.length - 1 ? [el("span", {}, ...said(s), ","), " "] : [el("span", {}, ...said(s))])));
}

/** The close-up of a word: its pieces as large tiles, each with its id, then any piece in no word that the server lists with it. */
function closeUpOf(doc: TokenDoc, f: Facts, word: number): HTMLElement {
  return el(
    "div",
    { class: "tk-tiles" },
    closeUp(doc, word, f).map((t) =>
      el(
        "span",
        { class: `tk-tile-big${t.id === null ? " none" : ""}${t.listed ? " listed" : ""}` },
        el("span", { class: "tk-tile-text", text: t.text }),
        el("span", { class: "tk-tile-id", text: t.id === null ? (t.note ?? "") : String(t.id) }),
        t.id !== null && t.note ? el("span", { class: "tk-tile-note", text: t.note }) : null,
        t.listed ? el("span", { class: "tk-tile-note", text: "in no word" }) : null,
      ),
    ),
  );
}

/** The picture with its narration, clock, reading line and close-up, then the two tables. */
function figure(doc: TokenDoc): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const f = factsOf(doc);
  const frames = story(doc, f);
  const pic = tokenRows(doc, f, "The text, one character to a cell, with its sentences, words and subwords in three rows under it. Point at a word to read it, or press the left and right arrow keys to walk the words, Home and End for the first and the last, and Escape to let go.");
  const says = el("p", { class: "turbo-says tk-says", role: "status" });
  const line = el("p", { class: "tk-reads", "aria-live": "polite" });
  const close = el("div", { class: "tk-close" });
  const idle = doc.words.length ? "Point at a word to see where it is, or click the picture and move through the words with the arrow keys." : "";
  const readingOf = (word: number, pieces: boolean) => {
    const wraps = pieces ? wrapReads(doc, f, word, pic.wrapped()) : "";
    return wordReads(doc, word, pieces, f) + (wraps ? " " + wraps : "");
  };
  // Let the browser fit both the lines and the tiles before a pointer
  // enters the table. A new line break can change the reading too.
  const reading = el("div", { class: "tk-reading" }, line, close);
  const reserve = el("div", { class: "tk-reserve tk-line-room", "aria-hidden": "true" });
  const sizeLines = () => {
    if (reserve.parentElement) {
      reserve.replaceChildren(...[idle, ...doc.words.map((_, i) => readingOf(i, true))].map((s) => el("p", {}, ...said(s))));
    }
  };
  const long = f.c.chars.length > PICTURE_MOST;
  if (!long) {
    const tiles = el("div", { class: "tk-reserve tk-tile-room", "aria-hidden": "true" }, doc.words.map((_, i) => closeUpOf(doc, f, i)));
    reading.append(reserve, tiles);
    sizeLines();
  } else {
    // A pasted book can have many thousands of words. Keep a scrollable
    // panel here instead of building a close-up for every word.
    reading.classList.add("tk-long");
    reading.tabIndex = 0;
    reading.setAttribute("role", "group");
    reading.setAttribute("aria-label", "The word and its subwords");
  }

  // The tables: each sentence counted both ways, and each word with the pieces the server lists with it.
  const sentenceRows = sentenceTable(doc);
  const sentences = el(
    "table",
    { class: "turbo-matrix vt-table tk-table" },
    el("thead", {}, el("tr", {}, ["sentence", "bytes", "words", "subwords"].map((h) => el("th", { scope: "col", text: h })))),
    el("tbody", {}, sentenceRows.map((r) => el("tr", { class: r[0] === "all" ? "tk-all" : undefined }, el("th", { scope: "row", text: r[0] }), r.slice(1).map((v) => el("td", { class: "num", text: v }))))),
  );
  const wordRows = new Map<number, HTMLElement>();
  const words = el(
    "table",
    { class: "turbo-matrix vt-table tk-table" },
    el("thead", {}, el("tr", {}, ["word", "sentence", "bytes", "text", "subwords"].map((h) => el("th", { scope: "col", text: h })))),
    el(
      "tbody",
      {},
      wordTable(doc, f).map((r, k) => {
        const tr = el("tr", {}, el("th", { scope: "row", class: "num", text: r[0] }), el("td", { class: "num", text: r[1] }), el("td", { class: "num", text: r[2] }), el("td", { class: "tk-text" }, ...said(r[3])), listed(subwordsOf(doc, k, f)));
        wordRows.set(k, tr);
        return tr;
      }),
    ),
  );
  const wordsBox = doc.words.length ? el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "Each word, with its subwords and their ids" }, words) : null;
  const tables = el(
    "div",
    { class: "vt-tables" },
    el("p", { class: "vt-caption", text: "Each sentence, counted in words and in subwords." }),
    el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "Each sentence, counted in words and in subwords" }, sentences),
    doc.words.length ? el("p", { class: "vt-caption", text: "Each word, with its subwords and their ids." }) : null,
    wordsBox,
  );
  // The table is one stop: the arrow keys on its box walk the words, as pointing at a row does. A tap picks the word, as a click in the picture does.
  if (wordsBox) rowWalk(wordsBox, [...wordRows.values()], (k, by) => point(k, by === "tap" ? "pick" : "hover"));

  // What has the focus: what the pointer is over, else what the reader picked, else the frame's own word.
  let at = 0;
  let picked: number | null = null;
  let hovered: number | null = null;
  let displayed: number | null = null;
  const render = (): void => {
    const frame = frames[at];
    const reader = hovered ?? picked;
    const focus = reader ?? frame.focus;
    pic.light(focus, reader === null ? frame.marked : []);
    const pieces = frame.rows.includes("pieces");
    line.replaceChildren(...said(focus === null ? idle : readingOf(focus, pieces)));
    keepInSight(line, reader !== null);
    close.replaceChildren(focus !== null && pieces ? closeUpOf(doc, f, focus) : "");
    // Scrolling one close-up should never hide the start of the next.
    if (long && focus !== displayed) {
      reading.scrollTop = 0;
      reading.scrollLeft = 0;
      displayed = focus;
    }
    for (const [k, tr] of wordRows) tr.classList.toggle("lit", k === focus);
  };

  let first = true;
  const ticker = clock(
    frames.length,
    (frame) => {
      at = frame;
      picked = null;
      says.replaceChildren(...said(frames[frame].says));
      pic.show(frames[frame], first || reduced ? 0 : CUT_MS);
      first = false;
      render();
    },
    { ms: FRAME_MS, times: readingTimes(frames.map((f) => plain(f.says)), FRAME_MS, CUT_MS, 0), label: "One text split three ways", reduced, autoplay: true },
  );
  // Play takes the story up again from where the reader left it.
  const play = ticker.querySelector<HTMLButtonElement>(".turbo-play");
  play?.addEventListener("click", () => {
    if (play.textContent === "Pause") {
      picked = null;
      render();
    }
  });

  function point(word: number | null, how: How): void {
    if (how === "hover") hovered = word;
    else {
      picked = word;
      hovered = null;
      // A word the reader picks holds the story where it is.
      if (word !== null && play?.textContent === "Pause") play.click();
    }
    render();
  }
  pic.onPoint(point);
  // A new layout can draw a piece in two parts, or in one again: the reading line says which.
  pic.onLayout(() => {
    sizeLines();
    render();
  });

  return el(
    "div",
    { class: "tk-figure" },
    el("div", { class: "turbo-stage tk-stage" }, says, pic.root, ticker, reading),
    tables,
  );
}
