// The call behind `run parse` and `run triples` (learn/treedoc.ts), and
// what the two blocks refuse to draw: what is sent, which model gets it,
// and how the sentences and their arcs are read from an answer.

import assert from "node:assert/strict";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import { AnalyzeProgressiveEventSchema, CapabilitiesResponseSchema, type AnalyzePipelineRequest } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode, TypedDocumentResultSchema, type TypedDocumentResult } from "../src/gen/turbo_typed_annotations_pb.js";
import type { Context } from "../src/learn/contract.js";
import { MOST_SENTENCES, MOST_WORDS, parse } from "../src/learn/runs/parse.js";
import { MOST_ROWS, MOST_WORDS as MOST_IN_TEXT, triples } from "../src/learn/runs/triples.js";
import { parsesOf } from "../src/learn/treedoc.js";
import type { Parse } from "../src/viz/deptree.js";
import { settings } from "./bookfixture.js";
import { DETECTIVE, OLD, STORY, TELESCOPE, treesOf, type Written } from "./treefixture.js";

const [PARSES, TAGS] = ["turbo-tagger:dependencies", "turbo-tagger:pos"];
const STEPS = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", PARSES];

/** A context whose server serves models with these head steps, by name. */
const serving = (models: Record<string, string[]>): Context => ({ served: create(CapabilitiesResponseSchema, { bundles: Object.entries(models).map(([name, headSteps]) => ({ name, headSteps })) }) }) as unknown as Context;

/** The answer a server gives for these sentences: every word has a number in the whole text. */
function answerOf(parses: readonly Parse[]): TypedDocumentResult {
  const at = (start: number, end: number, value: object) => ({ spans: [{ start, end }], value });
  const all = parses.flatMap((p) => p.words);
  const first = parses.map((_, k) => parses.slice(0, k).reduce((sum, p) => sum + p.words.length, 0));
  const arcs = parses.flatMap((p, k) => p.words.map((w, i) => at(w.start, w.end, { case: "dependency", value: { tagset: "deps", targetIndex: first[k] + i, relation: w.relation, ...(w.head === null ? {} : { headIndex: first[k] + w.head }) } })));
  const tagged = all.some((w) => w.tag);
  return create(TypedDocumentResultSchema, {
    rawText: parses[0]?.text ?? "",
    layers: [
      { id: "turbo:sentences", annotations: parses.map((p) => at(p.start, p.end, { case: "sentence", value: {} })) },
      { id: "turbo:tokens", annotations: all.map((w) => at(w.start, w.end, { case: "token", value: {} })) },
      { id: "turbo:dependencies", annotations: arcs },
      ...(tagged ? [{ id: "turbo:pos", annotations: all.map((w) => at(w.start, w.end, { case: "posTag", value: { tag: w.tag } })) }] : []),
    ],
  } as never);
}
const eventOf = (...sentences: Written[]) => create(AnalyzeProgressiveEventSchema, { event: { case: "complete", value: { typed: answerOf(treesOf(...sentences)) } } } as never);

test("both blocks send the text once, with the steps that end in the parser's", () => {
  const ctx = serving({ embeds: [], parser: [PARSES] });
  for (const block of [parse, triples]) {
    const request = block.request(settings({ text: ["Fogg saw it.", "He left."] }), ctx) as AnalyzePipelineRequest;
    assert.deepEqual([request.text, request.steps, request.model], ["Fogg saw it.\nHe left.", STEPS, "parser"]);
    assert.deepEqual([request.typedResult?.view, request.typedResult?.offsets], [0, OffsetMode.UTF16]);
    assert.equal(block.method.name, "AnalyzeDocumentProgressive");
    assert.equal(block.off(settings({}), ctx), "");
  }
});

test("the parts of speech are asked for when the parser's model gives them too", () => {
  const ctx = serving({ parser: [PARSES], syntax: [TAGS, PARSES], tags: [TAGS] });
  const steps = (model?: string): string[] => (parse.request(settings({ text: ["He left."], ...(model ? { model: [model] } : {}) }), ctx) as AnalyzePipelineRequest).steps;
  assert.throws(() => steps(), /^Error: Choose a model\.$/);
  assert.deepEqual(steps("parser"), STEPS);
  assert.deepEqual(steps("syntax"), [...STEPS, TAGS]);
});

test("the reader picks among the models that parse, unless the lesson names one", () => {
  const ctx = serving({ parser: [PARSES], tags: [TAGS], syntax: [TAGS, PARSES] });
  const picks = parse.picks!(settings({ text: ["He left."] }), ctx);
  assert.deepEqual(picks.map((p) => p.key), ["text", "model"]);
  const model = picks[1];
  if (model.kind !== "choice") throw new Error("the model is a choice");
  assert.deepEqual(model.options.map((o) => o.value), ["parser", "syntax"]);
  assert.deepEqual(parse.picks!(settings({ text: ["He left."], model: ["syntax"] }), ctx).map((p) => p.key), ["text"]);
});

test("a server without a parser holds the blocks back and says what is missing", () => {
  assert.equal(parse.off(settings({}), { served: null } as unknown as Context), "", "not known yet");
  assert.match(triples.off(settings({}), serving({ tags: [TAGS] })), /turbo-tagger:dependencies/);
  assert.equal(parse.off(settings({ model: ["tags"] }), serving({ tags: [TAGS], parser: [PARSES] })), "The server does not serve the model tags, or it is no parser. Load it in the workbench's Models tab.");
  assert.equal(parse.off(settings({ model: ["parser"] }), serving({ parser: [PARSES] })), "");
});

test("a sentence is read with its heads counted in the sentence", () => {
  const written = treesOf(...STORY);
  assert.deepEqual(parsesOf(answerOf(written)), written);
  const tagged = treesOf(["He won.", "2/nsubj=PRON 0/root=VERB"]);
  assert.deepEqual(parsesOf(answerOf(tagged)), tagged);
});

test("a head in another sentence, or in none, makes a sentence no tree, and a word without an arc is an error", () => {
  const answer = answerOf(treesOf(DETECTIVE, OLD));
  const arcs = answer.layers[2].annotations;
  const arcOf = (k: number) => {
    const { value } = arcs[k];
    if (value.case !== "dependency") throw new Error("an arc");
    return value.value;
  };
  arcOf(9).headIndex = 0;
  assert.equal(parsesOf(answer)[1].words[0].head, -1);
  const drawn = (block: typeof parse, typed: TypedDocumentResult) => () => block.draw({} as HTMLElement, create(AnalyzeProgressiveEventSchema, { event: { case: "complete", value: { typed } } } as never), {} as never, {} as never);
  const refused = { message: "the heads of a sentence do not make a tree" };
  for (const block of [parse, triples]) assert.throws(drawn(block, answer), refused);
  // Words that are each other's heads: "detective" hangs from "arrested", and now "arrested" hangs from "detective".
  const circle = answerOf(treesOf(DETECTIVE));
  const { value } = circle.layers[2].annotations[5];
  if (value.case !== "dependency") throw new Error("an arc");
  value.value.headIndex = 1;
  for (const block of [parse, triples]) assert.throws(drawn(block, circle), refused);
  arcs.pop();
  assert.throws(() => parsesOf(answer), { message: "the answer has no head for word 14 of the text" });
});

test("a block says why it draws nothing", () => {
  const drawn = (block: typeof parse, ...sentences: Written[]) => () => block.draw({} as HTMLElement, sentences.length ? eventOf(...sentences) : create(AnalyzeProgressiveEventSchema, { event: { case: "complete", value: { typed: create(TypedDocumentResultSchema, { rawText: "...", layers: [{ id: "turbo:sentences" }, { id: "turbo:tokens" }, { id: "turbo:dependencies" }] } as never) } } } as never), {} as never, {} as never);
  const long = (n: number): Written => [Array.from({ length: n }, () => "so").join(" "), Array.from({ length: n }, (_, i) => (i ? "1/x" : "0/root")).join(" ")];
  assert.throws(drawn(parse), { message: "the text has no word in it" });
  assert.throws(drawn(parse, long(MOST_WORDS + 1)), { message: "a sentence has 33 words, and this block draws at most 32" });
  assert.throws(drawn(parse, ...Array.from({ length: MOST_SENTENCES + 1 }, () => TELESCOPE)), { message: "the text has 9 sentences, and this block draws at most 8" });
  assert.throws(drawn(triples, ...Array.from({ length: MOST_ROWS + 1 }, () => TELESCOPE)), { message: "the text has 17 verbs with a subject and an object, and this block draws at most 16" });
  assert.throws(drawn(triples, long(MOST_IN_TEXT + 1)), { message: "the text has 251 words, and this block draws at most 250" });
});
