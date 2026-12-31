// Compare YAKE phrases and model vocabulary entries on the same passage.
// The reply numbers the terms of a sparse vector and does not name them.
// The words a reader guesses are cut by the model's own tokenizer, which
// gives each word its number, and so the page can name a term.
import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { AnalysisService, AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { LayerWireStatus, OffsetMode, type TypedDocumentResult } from "../../gen/turbo_typed_annotations_pb.js";
import { phraseReads, phraseRows, phraseStory, shared, sparseStory, termReads, termRows, type Phrase, type Place, type SparseDoc, type Term } from "../../viz/saliencestory.js";
import { analyzed, layerOf, spanOf, typedOf } from "../analysis.js";
import { recipe, type Context } from "../contract.js";
import { hueKey, rankFigure } from "../ranklist.js";
import { textOf } from "../viewdoc.js";

const model = "opensearch-neural-sparse-encoding-v1";
/** Vocabulary entry 100 of the pinned model stands for every piece it does not know. */
const UNKNOWN = 100;
const WORDS = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped"];
const SPARSE = ["turbo-structure:blocks", ...WORDS, "turbo:structure-boundaries", "turbo:subwords", "turbo:chunker", "turbo:sparse"];

/** What a run asks besides the passage. */
interface Asked {
  guesses: string[];
  query: string;
}
const asked = new WeakMap<AnalyzePipelineRequest, Asked>();
const came = new WeakMap<AnalyzeProgressiveEvent, SparseDoc>();

function annotations(doc: TypedDocumentResult, id: string) {
  const layer = layerOf(doc, id);
  if (!layer || layer.status !== LayerWireStatus.OK) throw new Error(`Missing or incomplete ${id}.`);
  return layer.annotations;
}

const sparseRequest = (text: string, steps: string[]): AnalyzePipelineRequest =>
  create(AnalyzePipelineRequestSchema, { docId: "lesson", text, steps, model, typedResult: { offsets: OffsetMode.UTF16 }, chunkBudget: steps.includes("turbo:chunker") ? { maxTokens: 510 } : undefined });

/** The number of each piece of a text, by the place it starts at. */
const piecesOf = (doc: TypedDocumentResult): { id: number; start: number; end: number }[] =>
  annotations(doc, "turbo:subwords").map((a) => {
    if (a.value.case !== "subword") throw new Error("Expected a piece of a word.");
    return { id: a.value.value.vocabId, ...spanOf(a) };
  });

/** The weights of a text, from the greatest down. */
export function weightsOf(doc: TypedDocumentResult): { id: number; weight: number; places: Place[] }[] {
  const layers = annotations(doc, "turbo:sparse-terms<turbo:view>");
  const value = layers[0]?.value;
  if (layers.length !== 1 || value?.case !== "sparseTerms") throw new Error("Expected one document.");
  const all = [...value.value.entries].sort((a, b) => b.weight - a.weight || a.termId - b.termId);
  if (all.some((e) => Boolean(e.span) !== Boolean(e.occurrences.length) || !Number.isFinite(e.weight) || e.weight <= 0)) throw new Error("Incomplete occurrence data or invalid term weight.");
  return all.map((e) => ({ id: e.termId, weight: e.weight, places: e.occurrences.map(({ start, end }) => ({ start, end })) }));
}

/** The number of each word that is one piece in the model's vocabulary; null for a word of several pieces and for one the model does not know. */
export function numbersOf(words: readonly string[], pieces: readonly { id: number; start: number; end: number }[]): (number | null)[] {
  let at = 0;
  return words.map((word) => {
    const piece = pieces.find((p) => p.start === at);
    const whole = piece?.end === at + word.length && piece.id !== UNKNOWN;
    at += word.length + 1;
    return whole ? piece!.id : null;
  });
}

async function second(text: string, want: Asked, doc: TypedDocumentResult, ctx: Context): Promise<SparseDoc> {
  const names = new Map<number, string>();
  let numbers: (number | null)[] = [];
  if (want.guesses.length) {
    const cut = typedOf(await analyzed(sparseRequest(want.guesses.join(" "), [...WORDS, "turbo:subwords"]), ctx));
    numbers = numbersOf(want.guesses, piecesOf(cut));
    numbers.forEach((id, i) => id !== null && names.set(id, want.guesses[i]));
  }
  const weights = new Map<number, number>();
  if (want.query) {
    const found = typedOf(await analyzed(sparseRequest(want.query, SPARSE), ctx));
    for (const p of piecesOf(found)) if (!names.has(p.id) && p.id !== UNKNOWN) names.set(p.id, want.query.slice(p.start, p.end));
    for (const e of weightsOf(found)) weights.set(e.id, e.weight);
  }
  const terms: Term[] = weightsOf(doc).map((t) => {
    const first = t.places[0];
    return { ...t, name: t.id === UNKNOWN ? "[UNK]" : first ? text.slice(first.start, first.end) : (names.get(t.id) ?? "") };
  });
  return { terms, guesses: want.guesses.map((word, i) => ({ word, id: numbers[i] })), query: want.query, asked: weights };
}

/** The passage over the list, with the places of what is read marked. */
function passage(text: string, places: (key: number) => readonly Place[]): { root: HTMLElement; light(key: number | null): void } {
  const root = el("p", { class: "sl-passage", text });
  return {
    root,
    light(key) {
      let from = 0;
      root.replaceChildren();
      for (const p of key === null ? [] : places(key)) {
        root.append(text.slice(from, p.start), el("mark", { text: text.slice(p.start, p.end) }));
        from = p.end;
      }
      root.append(text.slice(from));
    },
  };
}

function keywords(text: string, phrases: Phrase[]): HTMLElement {
  return rankFigure({
    frames: phraseStory(phrases),
    heads: ["#", "phrase", "score"],
    label: "The phrases that YAKE kept",
    plays: "The phrases in the order of the text, then by score",
    idle: "Point at a phrase to find it in the passage.",
    reads: (i) => phraseReads(phrases, i),
    above: passage(text, (i) => [phrases[i].place]),
    dense: true,
    caption: "The phrases in the order of the text",
    columns: ["phrase", "score"],
    rows: phraseRows(phrases),
  });
}

function sparse(text: string, doc: SparseDoc): HTMLElement {
  const places = new Map(doc.terms.map((t) => [t.id, t.places]));
  return rankFigure({
    frames: sparseStory(doc),
    heads: ["#", "term", "weight"],
    label: "The terms with the greatest weight",
    plays: "The terms of the passage, the terms the model added, and a search",
    idle: "Point at a term to find it in the passage.",
    reads: (id) => termReads(doc, id),
    above: passage(text, (id) => places.get(id) ?? []),
    below: hueKey(["in the passage", "added by the model"], [0, 5]),
    dense: true,
    caption: `The heaviest of the ${doc.terms.length} terms, the added ones that were guessed${shared(doc).length ? " and the ones the search shares" : ""}`,
    columns: ["term", "number", "weight", "places"],
    rows: termRows(doc),
  });
}

export const salience = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  lead: true,
  off(settings, ctx) {
    if (settings.one("mode") !== "sparse" || ctx.served?.bundles.some((b) => b.name === model && b.sparseEmbeddings)) return "";
    return "The comparison needs the local OpenSearch sparse model. See Setting up below. You can run the keywords above without it.";
  },
  picks(settings) {
    const text = { kind: "lines" as const, key: "text", label: "Passage", values: settings.all("text"), whole: true };
    if (settings.one("mode") !== "sparse") return [text];
    return [
      { kind: "line", key: "guess", label: "Guess the words the model added", value: settings.one("guess") ?? "" },
      { kind: "line", key: "query", label: "Search for", value: settings.one("query") ?? "" },
      text,
      { kind: "choice", key: "model", label: "Model", options: [{ value: model, label: model }] },
    ];
  },
  request(settings) {
    const text = textOf(settings);
    if (!text.trim() || [...text].length > 600) throw new Error("Use 1 to 600 characters.");
    const mode = settings.one("mode") ?? "keywords";
    if (mode !== "keywords" && mode !== "sparse") throw new Error("Choose keywords or sparse.");
    if (settings.one("model") && (mode !== "sparse" || settings.one("model") !== model)) throw new Error("Unexpected model.");
    if (mode === "keywords") return create(AnalyzePipelineRequestSchema, { docId: "lesson", text, steps: [...WORDS, "turbo-stem:terms", "turbo-keywords:yake"], typedResult: { offsets: OffsetMode.UTF16 } });
    const guesses = [...new Set((settings.one("guess") ?? "").toLowerCase().replaceAll(",", " ").split(" ").filter(Boolean))];
    const query = (settings.one("query") ?? "").trim();
    if (guesses.length > 40 || guesses.join(" ").length > 300 || query.length > 100) throw new Error("Use at most 40 guesses and a search of at most 100 characters.");
    const request = sparseRequest(text, SPARSE);
    asked.set(request, { guesses, query });
    return request;
  },
  calls: (request) => {
    const want = asked.get(request);
    return 1 + (want?.guesses.length ? 1 : 0) + (want?.query ? 1 : 0);
  },
  async call(request, ctx) {
    const event = await analyzed(request, ctx);
    const want = asked.get(request);
    if (want) {
      const doc = typedOf(event);
      if (piecesOf(doc).length > 510) throw new Error("Use at most 510 pieces.");
      came.set(event, await second(request.text, want, doc, ctx));
    }
    return event;
  },
  draw(box, event, request) {
    const { text } = request;
    if (request.model) {
      const doc = came.get(event);
      if (!doc) throw new Error("This drawing needs the live replies for the guesses and the search.");
      const added = doc.terms.filter((t) => !t.places.length).length;
      return box.replaceChildren(el("p", { class: "turbo-note", text: `${request.model}. ${doc.terms.length} terms, ${added} added.` }), sparse(text, doc));
    }
    const phrases = annotations(typedOf(event), "turbo:keywords").map((a): Phrase => {
      if (a.value.case !== "keyword" || !Number.isFinite(a.value.value.score)) throw new Error("Expected a keyword and score.");
      return { text: a.value.value.phrase, score: a.value.value.score, place: spanOf(a) };
    });
    box.replaceChildren(phrases.length ? keywords(text, phrases) : el("p", { text: "YAKE kept no phrase of this passage." }));
  },
});
