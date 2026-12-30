// `turbo run lemmas`: one analysis of an English text that finds its
// words, marks the stopwords, cuts each word to its stem with rules, and
// has a model say each word's part of speech and lemma. The picture has
// the words in the middle, the stems at the left and the lemmas at the
// right. The table has one row for each word.

import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService, AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { OffsetMode, type TypedAnnotation, type TypedDocumentResult } from "../../gen/turbo_typed_annotations_pb.js";
import { HEADINGS, cells, lanesOf, reads, rowsOf, story, type Focus, type LemmaDoc, type LemmaWord } from "../../viz/lemmastory.js";
import { analyzed, annotationsOf, spanOf, typedOf } from "../analysis.js";
import { recipe, type Context, type Settings } from "../contract.js";
import { where } from "../devices.js";
import { lemmaLanes } from "../lemmalanes.js";
import { howOf, narrated } from "../narrated.js";
import { unmet } from "../needs.js";
import { rowWalk } from "../rowwalk.js";
import { textOf } from "../viewdoc.js";

/** The steps, in the order they run. Only the last two are a model's. */
const [TAGS, LEMMAS] = ["turbo-tagger:pos", "turbo-tagger:lemmas"];
export const STEPS: readonly string[] = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-stopword:bundled", "turbo-stem:stemmer", TAGS, LEMMAS];

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 3800;
const MOVE_MS = 1900;

/** The most rows the picture has. */
export const MOST_ROWS = 24;

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at a word, a stem or a lemma to see what a search for it finds.";

/** The served models that say both the part of speech and the lemma of a word. */
const models = (ctx: Pick<Context, "served">): string[] => (ctx.served?.bundles ?? []).filter((b) => [TAGS, LEMMAS].every((s) => b.headSteps.includes(s))).map((b) => b.name);

/** The words of an answer. What a layer says of a word stands at the word's own place in the text. */
export function wordsOf(typed: TypedDocumentResult): LemmaWord[] {
  const layer = (id: string): Map<string, TypedAnnotation["value"]> => new Map(annotationsOf(typed, id).map((a) => [placeOf(a), a.value]));
  const [stops, stems, tags, lemmas] = ["turbo:stopwords", "turbo:stems", "turbo:pos", "turbo:lemmas"].map(layer);
  return annotationsOf(typed, "turbo:tokens").map((token) => {
    const { start, end } = spanOf(token);
    const [written, place] = [typed.rawText.slice(start, end), placeOf(token)];
    const [stop, stem, tag, lemma] = [stops, stems, tags, lemmas].map((all) => all.get(place));
    return {
      start,
      end,
      written,
      stem: (stem?.case === "stem" && stem.value.stem) || written,
      lemma: (lemma?.case === "lemma" && lemma.value.lemma) || written,
      tag: tag?.case === "posTag" ? tag.value.tag : "",
      stop: stop?.case === "stopwordFlag" && stop.value.isStopword,
    };
  });
}

/** Where an annotation is, as one key. */
function placeOf(a: TypedAnnotation): string {
  const { start, end } = spanOf(a);
  return `${start} to ${end}`;
}

export const lemmas = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  off: (settings, ctx) => {
    if (!ctx.served) return "";
    const want = settings.one("model");
    if (want && !models(ctx).includes(want)) return `The server does not serve the model ${want}, or it gives no lemmas. Load it in the workbench's Models tab.`;
    if (models(ctx).length) return "";
    // One model has to have both. The step that no model has says what to load.
    const lacks = [LEMMAS, TAGS].map((name) => unmet({ kind: "step", name }, ctx.served, null)).find((why) => why);
    return lacks ?? "No single model on this server gives both parts of speech and lemmas. Load one that does in the workbench's Models tab.";
  },
  picks: (settings, ctx) => [
    { kind: "lines", key: "text", label: "The text, in English", values: settings.all("text"), whole: true },
    ...(settings.one("model") ? [] : [{ kind: "choice" as const, key: "model", label: "Model", options: models(ctx).map((name) => ({ value: name, label: [name, where(ctx.served, name)].filter(Boolean).join(" on ") })) }]),
  ],
  request: (settings: Settings, ctx) =>
    create(AnalyzePipelineRequestSchema, { docId: "lesson", text: textOf(settings), steps: [...STEPS], model: settings.one("model") ?? models(ctx)[0] ?? "", typedResult: { view: 0, offsets: OffsetMode.UTF16 } }),
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer) {
    const typed = typedOf(answer);
    const doc: LemmaDoc = { text: typed.rawText, words: wordsOf(typed) };
    const rows = rowsOf(doc).length;
    if (!rows) throw new Error(`${doc.words.length ? "every word of the text is a stopword" : "the text has no words"}, so there is nothing to draw`);
    if (rows > MOST_ROWS) throw new Error(`the text has ${rows} words that are not stopwords, and this block draws at most ${MOST_ROWS}`);
    box.replaceChildren(figure(doc));
  },
});

let figures = 0;

/** The figure: the narration, the picture, the clock, the reading line, then the table. */
function figure(doc: LemmaDoc): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `lm-${++figures}`;
  const lanes = lanesOf(doc);
  const frames = story(doc, lanes);
  const view = lemmaLanes(doc, lanes, "The words with their stems and their lemmas. Up and Down walk the words, Left goes to a word's stem and Right to its lemma.");

  const rowEls = lanes.rows.map((w) => {
    const [word, ...rest] = cells(w);
    return el("tr", {}, el("th", { scope: "row", text: word }), rest.map((text) => el("td", { text })));
  });
  const table = el("table", { class: "turbo-matrix vt-table lm-table", "aria-labelledby": `${id}-t` }, el("thead", {}, el("tr", {}, HEADINGS.map((h) => el("th", { scope: "col", text: h })))), el("tbody", {}, rowEls));
  const tableBox = el("div", { class: "turbo-scroll st-scroll", tabindex: "0", role: "group", "aria-label": "The words, one per row" }, table);

  const readings: Focus[] = [...lanes.rows.map((_, row) => ({ row })), ...lanes.stems.map((_, stem) => ({ stem })), ...lanes.lemmas.map((_, lemma) => ({ lemma }))];
  const told = narrated<Focus>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "From the words to their stems and lemmas",
      idle: IDLE,
      readings: readings.map((f) => reads(lanes, f)),
      reads: (focus) => reads(lanes, focus),
      show: (frame, ms) => view.show(frames[frame], ms),
      light(focus) {
        view.light(focus);
        const lit = !focus ? [] : "row" in focus ? [focus.row] : "stem" in focus ? lanes.stems[focus.stem].rows : lanes.lemmas[focus.lemma].rows;
        rowEls.forEach((tr, row) => tr.classList.toggle("lit", lit.includes(row)));
      },
    },
    reduced,
  );
  view.onPoint((focus, by) => told.point(focus, howOf(by)));
  rowWalk(tableBox, rowEls, (row, by) => told.point(row === null ? null : { row }, howOf(by)));

  return el(
    "div",
    { class: "st-figure" },
    el("div", { class: "turbo-stage st-stage" }, told.says, view.root, told.clock, told.line),
    el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id: `${id}-t`, text: "Each word that is not a stopword, with its part of speech, its stem and its lemma." }), tableBox),
  );
}
