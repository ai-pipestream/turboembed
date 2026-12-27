// `turbo run stems`: a text and a search, each through `AnalyzeQuery` in
// one language. The server gives every word in lower case, in some
// languages without its accents, its stem, and whether it is a stopword.
// The picture plays how the words of the text get to the cards of an
// index and how the search finds them there. The table has one row for
// each stem.

import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService } from "../../gen/turbo_analysis_pb.js";
import { AnalyzeQueryRequestSchema, QueryTermFormProto, type AnalyzeQueryRequest, type AnalyzeQueryResponse } from "../../gen/turbo_analyze_query_pb.js";
import { OffsetMode } from "../../gen/turbo_typed_annotations_pb.js";
import { groupsOf, rows, stemReads, stopRow, story, wordReads, type StemDoc, type Word } from "../../viz/stemstory.js";
import { recipe, type Pick, type Settings } from "../contract.js";
import { howOf, narrated } from "../narrated.js";
import { rowWalk } from "../rowwalk.js";
import { stemCards, type Focus } from "../stemcards.js";
import { textOf } from "../viewdoc.js";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 3600;
const MOVE_MS = 1700;

/** The longest text the picture draws, in characters. */
export const MOST_CHARS = 600;

/** The languages that the server has both a stemmer and a list of stopwords for. */
export const LANGUAGES: readonly (readonly [code: string, name: string])[] = [
  ["en", "English"],
  ["da", "Danish"],
  ["nl", "Dutch"],
  ["fi", "Finnish"],
  ["fr", "French"],
  ["de", "German"],
  ["it", "Italian"],
  ["pt", "Portuguese"],
  ["ru", "Russian"],
  ["es", "Spanish"],
];

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a word to see its stem and what a search for it finds.";

/** The language a block's settings name, English when they name none. */
export function languageOf(settings: Settings): string {
  const code = settings.one("language") ?? LANGUAGES[0][0];
  if (!LANGUAGES.some(([c]) => c === code)) throw new Error(`language is ${code}, and it must be one of ${LANGUAGES.map(([c]) => c).join(", ")}`);
  return code;
}

export const named = (code: string): string => LANGUAGES.find(([c]) => c === code)?.[1] ?? code;

/** The request for one text: its words as the rules of `language` get them, and their stems. */
export function requestOf(query: string, language: string): AnalyzeQueryRequest {
  const field = (name: string, termForm: QueryTermFormProto) => ({ field: name, language, termForm });
  return create(AnalyzeQueryRequestSchema, { query, offsets: OffsetMode.UTF16, fieldProfiles: [field("folded", QueryTermFormProto.QUERY_TERM_FORM_FOLDED), field("stem", QueryTermFormProto.QUERY_TERM_FORM_STEM)] });
}

/** The words of an answer to `requestOf`: the two fields have the same words, by their number. */
export function wordsOf(answer: AnalyzeQueryResponse): Word[] {
  const field = (name: string) => {
    const f = answer.fields.find((p) => p.field === name);
    if (!f) throw new Error(`the answer has no field ${name}`);
    return f.bm25Terms;
  };
  const folded = new Map(field("folded").map((t) => [t.ordinal, t.term]));
  return field("stem").map((t) => ({ start: t.spanStart, end: t.spanEnd, written: t.surface, folded: folded.get(t.ordinal) ?? t.term, stem: t.term, stop: t.isStopword }));
}

/** What a run was asked to search for, by the request it made, and the answer for that, by the answer for the text. */
const searches = new WeakMap<AnalyzeQueryRequest, string>();
const alongside = new WeakMap<AnalyzeQueryResponse, AnalyzeQueryResponse>();

export function stemsRequest(settings: Settings): AnalyzeQueryRequest {
  const [text, query] = [textOf(settings), (settings.one("query") ?? "").trim()];
  if (!query) throw new Error("there is nothing to search for: write a word in the box");
  const size = [...text].length;
  if (size > MOST_CHARS) throw new Error(`the text has ${size} characters, and this block draws at most ${MOST_CHARS}`);
  const request = requestOf(text, languageOf(settings));
  searches.set(request, query);
  return request;
}

export const stems = recipe<AnalyzeQueryRequest, AnalyzeQueryResponse>({
  method: AnalysisService.method.analyzeQuery,
  // A stemmer is a set of rules, and the stopwords are a list: neither needs a model.
  off: () => "",
  picks: (settings): Pick[] => [
    { kind: "lines", key: "text", label: "The text", values: settings.all("text"), whole: true },
    { kind: "line", key: "query", label: "Search for", value: settings.one("query") ?? "" },
    { kind: "choice", key: "language", label: "Language", options: LANGUAGES.map(([value, label]) => ({ value, label })), now: languageOf(settings) },
  ],
  request: stemsRequest,
  async call(request, ctx) {
    const [answer, search] = await Promise.all([request, requestOf(searches.get(request) ?? "", request.fieldProfiles[0].language)].map((r) => ctx.clients.analysis.analyzeQuery(r, { signal: ctx.signal })));
    alongside.set(answer, search);
    return answer;
  },
  draw(box, answer, request) {
    const search = alongside.get(answer);
    const doc: StemDoc = { language: named(request.fieldProfiles[0]?.language ?? ""), text: request.query, words: wordsOf(answer), query: searches.get(request) ?? "", asked: search ? wordsOf(search) : [] };
    box.replaceChildren(figure(doc));
  },
});

let figures = 0;

/** The figure: the narration, the picture, the clock, the reading line, then the table. */
export function figure(doc: StemDoc): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `st-${++figures}`;
  const frames = story(doc);
  const groups = groupsOf(doc.words);
  const view = stemCards(doc, "The text and the cards of its index. The left and right arrow keys walk the words of the text.");

  const line = (r: { stem: string; words: string; count: number }, cls?: string) => el("tr", { class: cls }, el("th", { scope: "row", text: r.stem }), el("td", { text: r.words }), el("td", { class: "num", text: String(r.count) }));
  const rowEls = rows(doc).map((r) => line(r));
  const stops = stopRow(doc);
  const table = el(
    "table",
    { class: "turbo-matrix vt-table st-table", "aria-labelledby": `${id}-t` },
    el("thead", {}, el("tr", {}, ["stem", "words of the text", "count"].map((h) => el("th", { scope: "col", text: h })))),
    el("tbody", {}, rowEls),
    stops.count ? el("tfoot", {}, line(stops)) : null,
  );
  const tableBox = el("div", { class: "turbo-scroll st-scroll", tabindex: "0", role: "group", "aria-label": "The stems, one per row" }, table);

  const told = narrated<Focus>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "From the text to the index",
      idle: IDLE,
      readings: [...doc.words.map((_, i) => wordReads(doc, i)), ...groups.map((g) => stemReads(doc, g.stem))],
      reads: (focus) => ("word" in focus ? wordReads(doc, focus.word) : stemReads(doc, focus.stem)),
      show: (frame, ms) => view.show(frames[frame], ms),
      light(focus) {
        view.light(focus);
        const word = focus && "word" in focus ? doc.words[focus.word] : null;
        const stem = focus && "stem" in focus ? focus.stem : word && !word.stop ? word.stem : null;
        rowEls.forEach((tr, k) => tr.classList.toggle("lit", groups[k].stem === stem));
      },
    },
    reduced,
  );
  view.onPoint((focus, by) => told.point(focus, howOf(by)));
  rowWalk(tableBox, rowEls, (i, by) => told.point(i === null ? null : { stem: groups[i].stem }, howOf(by)));

  return el(
    "div",
    { class: "st-figure" },
    el("div", { class: "turbo-stage st-stage" }, told.says, view.root, told.clock, told.line),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id: `${id}-t`, text: "Each stem, with the words of the text that have it." }), tableBox),
  );
}
