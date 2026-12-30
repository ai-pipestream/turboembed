// The calls behind `run stems` and `run lemmas`, against a made-up
// server: what is sent, how an answer is read, and what each block
// refuses before it sends anything.

import assert from "node:assert/strict";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import type { AnalyzePipelineRequest } from "../src/gen/turbo_analysis_pb.js";
import { AnalyzeQueryResponseSchema, QueryTermFormProto, type AnalyzeQueryRequest, type AnalyzeQueryResponse } from "../src/gen/turbo_analyze_query_pb.js";
import { CapabilitiesResponseSchema } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode, TypedDocumentResultSchema } from "../src/gen/turbo_typed_annotations_pb.js";
import type { Context } from "../src/learn/contract.js";
import { lemmas, STEPS, wordsOf as lemmaWords } from "../src/learn/runs/lemmas.js";
import { LANGUAGES, languageOf, MOST_CHARS, stems, wordsOf } from "../src/learn/runs/stems.js";
import { settings } from "./bookfixture.js";

const NONE = {} as Context;
const ASK = { text: ["No traveller had", "ever travelled so fast."], query: [" travels "], language: ["en"] };

/** The answer for a text: every word of more than three letters is no stopword, and its stem is its first six letters. */
function answerFor(query: string): AnalyzeQueryResponse {
  const terms = [...query.matchAll(/\p{L}+/gu)].map((m, ordinal) => ({ ordinal, surface: m[0], spanStart: m.index, spanEnd: m.index + m[0].length, isStopword: m[0].length < 4 }));
  const field = (name: string, term: (word: string) => string) => ({ field: name, bm25Terms: terms.map((t) => ({ ...t, term: term(t.surface.toLowerCase()) })) });
  return create(AnalyzeQueryResponseSchema, { fields: [field("folded", (w) => w), field("stem", (w) => w.slice(0, 6))] });
}

function asking(): { ctx: Context; asked: AnalyzeQueryRequest[]; signal: AbortSignal } {
  const asked: AnalyzeQueryRequest[] = [];
  const { signal } = new AbortController();
  const analysis = {
    async analyzeQuery(request: AnalyzeQueryRequest, options: { signal: AbortSignal }) {
      assert.equal(options.signal, signal, "a run that is stopped stops both calls");
      asked.push(request);
      return answerFor(request.query);
    },
  };
  return { ctx: { signal, clients: { analysis } } as unknown as Context, asked, signal };
}

test("run stems sends the text and the search in the same language, each for its words and their stems", async () => {
  const { ctx, asked } = asking();
  const s = settings({ ...ASK, language: ["fr"] });
  const answer = (await stems.call(stems.request(s, ctx) as AnalyzeQueryRequest, ctx)) as AnalyzeQueryResponse;
  assert.deepEqual(asked.map((r) => r.query), ["No traveller had\never travelled so fast.", "travels"]);
  for (const r of asked) {
    assert.equal(r.offsets, OffsetMode.UTF16);
    assert.deepEqual(r.fieldProfiles.map((f) => [f.field, f.language, f.termForm]), [["folded", "fr", QueryTermFormProto.QUERY_TERM_FORM_FOLDED], ["stem", "fr", QueryTermFormProto.QUERY_TERM_FORM_STEM]]);
  }
  assert.equal(wordsOf(answer).length, 7, "the block draws the answer for the text");
  assert.equal(stems.method.name, "AnalyzeQuery");
  assert.equal(stems.off(s, NONE), "", "stemming needs no model");
});

test("a word of the answer has its folded form, its stem and its place, by its number in the text", () => {
  const answer = answerFor("The Travellers");
  assert.deepEqual(wordsOf(answer), [
    { start: 0, end: 3, written: "The", folded: "the", stem: "the", stop: true },
    { start: 4, end: 14, written: "Travellers", folded: "travellers", stem: "travel", stop: false },
  ]);
  answer.fields.pop();
  assert.throws(() => wordsOf(answer), { message: "the answer has no field stem" });
});

test("run stems is in English when the block names no language, and refuses one the server has no list for", () => {
  assert.equal(languageOf(settings({})), "en");
  assert.equal(languageOf(settings({ language: ["fi"] })), "fi");
  assert.throws(() => languageOf(settings({ language: ["tr"] })), { message: "language is tr, and it must be one of en, da, nl, fi, fr, de, it, pt, ru, es" });
  const picks = stems.picks!(settings({ ...ASK, language: ["ru"] }), NONE);
  assert.deepEqual(picks.map((p) => [p.kind, p.key]), [["lines", "text"], ["line", "query"], ["choice", "language"]]);
  const language = picks[2];
  if (language.kind !== "choice") throw new Error("the language is a choice");
  assert.deepEqual([language.now, language.options.length], ["ru", LANGUAGES.length]);
});

test("run stems refuses a search for nothing and a text too long to draw", () => {
  assert.throws(() => stems.request(settings({ ...ASK, query: ["  "] }), NONE), { message: "there is nothing to search for: write a word in the box" });
  // This letter is one character, and two units of UTF-16.
  const long = "𝑎".repeat(MOST_CHARS);
  assert.ok(stems.request(settings({ ...ASK, text: [long] }), NONE));
  assert.throws(() => stems.request(settings({ ...ASK, text: [`${long}𝑎`] }), NONE), { message: "the text has 601 characters, and this block draws at most 600" });
});

/** A context whose server serves models with these head steps, by name. */
const serving = (models: Record<string, string[]>): Context => ({ served: create(CapabilitiesResponseSchema, { bundles: Object.entries(models).map(([name, headSteps]) => ({ name, headSteps })) }) }) as unknown as Context;
const BOTH = ["turbo-tagger:pos", "turbo-tagger:lemmas"];

test("run lemmas sends one request with its six steps to the model that has both of its heads", () => {
  const ctx = serving({ tags: ["turbo-tagger:pos"], syntax: BOTH });
  const request = lemmas.request(settings({ text: ["He left."] }), ctx) as AnalyzePipelineRequest;
  assert.deepEqual([request.text, request.steps, request.model, request.typedResult?.view, request.typedResult?.offsets], ["He left.", [...STEPS], "syntax", 0, OffsetMode.UTF16]);
  assert.equal(lemmas.off(settings({}), ctx), "");
  assert.equal(lemmas.method.name, "AnalyzeDocumentProgressive");
  const picks = lemmas.picks!(settings({ text: ["He left."] }), ctx);
  assert.deepEqual(picks.map((p) => p.key), ["text", "model"]);
  assert.deepEqual(lemmas.picks!(settings({ text: ["He left."], model: ["syntax"] }), ctx).map((p) => p.key), ["text"], "a block that names its model offers no other");
});

test("run lemmas is off without a model that gives lemmas, and says so", () => {
  assert.equal(lemmas.off(settings({}), { served: null } as unknown as Context), "", "not known yet");
  assert.match(lemmas.off(settings({}), serving({ tags: ["turbo-tagger:pos"] })), /turbo-tagger:lemmas/);
  assert.match(lemmas.off(settings({}), serving({ lemmas: ["turbo-tagger:lemmas"] })), /turbo-tagger:pos/);
  // One request goes to one model, so two that have a head each are not enough.
  assert.equal(lemmas.off(settings({}), serving({ tags: ["turbo-tagger:pos"], lemmas: ["turbo-tagger:lemmas"] })), "No single model on this server gives both parts of speech and lemmas. Load one that does in the workbench's Models tab.");
  assert.equal(lemmas.off(settings({ model: ["tags"] }), serving({ tags: ["turbo-tagger:pos"], syntax: BOTH })), "The server does not serve the model tags, or it gives no lemmas. Load it in the workbench's Models tab.");
  assert.equal(lemmas.off(settings({ model: ["syntax"] }), serving({ syntax: BOTH })), "");
});

test("a word has what each layer says at its own place, in whatever order the layer is", () => {
  const at = (start: number, end: number, value: object) => ({ spans: [{ start, end }], value });
  const typed = create(TypedDocumentResultSchema, {
    rawText: "He didn't go",
    layers: [
      { id: "turbo:tokens", annotations: [at(0, 2, { case: "token", value: {} }), at(3, 9, { case: "token", value: {} }), at(10, 12, { case: "token", value: {} })] },
      { id: "turbo:stopwords", annotations: [at(0, 2, { case: "stopwordFlag", value: { isStopword: true } }), at(3, 9, { case: "stopwordFlag", value: { isStopword: false } })] },
      { id: "turbo:stems", annotations: [at(3, 9, { case: "stem", value: { stem: "didn" } })] },
      { id: "turbo:pos", annotations: [at(10, 12, { case: "posTag", value: { tag: "VERB" } }), at(0, 2, { case: "posTag", value: { tag: "PRON" } }), at(3, 9, { case: "posTag", value: { tag: "AUX" } })] },
      { id: "turbo:lemmas", annotations: [at(3, 9, { case: "lemma", value: { lemma: "do" } })] },
    ],
  } as never);
  assert.deepEqual(lemmaWords(typed), [
    { start: 0, end: 2, written: "He", stem: "He", lemma: "He", tag: "PRON", stop: true },
    { start: 3, end: 9, written: "didn't", stem: "didn", lemma: "do", tag: "AUX", stop: false },
    { start: 10, end: 12, written: "go", stem: "go", lemma: "go", tag: "VERB", stop: false },
  ]);
});
