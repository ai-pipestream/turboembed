// The parts of `run normalize` and `run pairs` that need no page: what
// each sends for its settings, which settings each refuses before it
// sends anything, and how the text of every view is read out of a real
// document graph. The stories the two figures tell of an answer are held
// by viznormstory.test.ts and vizpairstory.test.ts.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { create } from "@bufbuild/protobuf";
import { AnalyzeProgressiveEventSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode } from "../src/gen/turbo_typed_annotations_pb.js";
import type { Context, Settings } from "../src/learn/contract.js";
import { MOST_STEPS, normRequest, normalizedOf, stepsOf, viewTexts } from "../src/learn/normdoc.js";
import { MOST_CHARS, MOST_QUERIES, normalize, normalizeRequest, queriesOf, queryPick, sameSteps } from "../src/learn/runs/normalize.js";
import { MOST_CHARS as MOST_WORD, MOST_PAIRS, pairs, wordsOf } from "../src/learn/runs/pairs.js";
import { GRAPH } from "./graphfixture.js";

const lines = (values: Record<string, string[]>): Settings => ({ one: (key) => values[key]?.[0], all: (key) => values[key] ?? [] });
const NOTHING = {} as Context;
const [NFC, FOLD] = ["turbo:normalize:nfc", "turbo:normalize:case-fold"];

/** A server that answers every analysis with an empty final event of its own, and what it was sent. */
function server(): { ctx: Context; sent: AnalyzePipelineRequest[]; answers: AnalyzeProgressiveEvent[] } {
  const sent: AnalyzePipelineRequest[] = [];
  const answers: AnalyzeProgressiveEvent[] = [];
  const analysis = {
    async *analyzeDocumentProgressive(request: AnalyzePipelineRequest) {
      sent.push(request);
      const event = create(AnalyzeProgressiveEventSchema, { event: { case: "complete", value: {} } });
      answers.push(event);
      yield event;
    },
  };
  return { ctx: { clients: { analysis }, signal: new AbortController().signal } as unknown as Context, sent, answers };
}

test("the steps are sent in the order they are given, and a step that makes no view is refused by its name", () => {
  assert.deepEqual(stepsOf(lines({ step: [FOLD, "turbo:normalize", NFC] })), [FOLD, "turbo:normalize", NFC]);
  assert.throws(() => stepsOf(lines({})), { message: "there is no step: write one or more in the box, such as turbo:normalize:nfkc" });
  for (const other of ["turbo-tokenize:uax29-untyped", "turbo:normalized-term-indexer", "nfc", "Turbo:normalize"]) {
    assert.throws(() => stepsOf(lines({ step: [NFC, other] })), { message: `"${other}" is not a normalization step. Their names start with turbo:normalize, as in turbo:normalize:nfkc` });
  }
  // The server chains no more than this, so a longer list is not sent.
  assert.equal(stepsOf(lines({ step: Array.from({ length: MOST_STEPS }, () => NFC) })).length, 8);
  assert.throws(() => stepsOf(lines({ step: Array.from({ length: MOST_STEPS + 1 }, () => NFC) })), { message: "there are 9 steps, and a call takes at most 8 normalization steps" });
});

test("a request asks for the view of its last step, in UTF-8 bytes, and names no model", () => {
  const request = normRequest("Fogg", [NFC, FOLD]);
  assert.deepEqual([request.docId, request.text, request.steps, request.model], ["lesson", "Fogg", [NFC, FOLD], ""]);
  assert.deepEqual([request.typedResult?.view, request.typedResult?.offsets], [2, OffsetMode.UTF8]);
});

test("run normalize reads the escapes in its text and its queries, and joins the lines of the text", () => {
  const settings = lines({ text: ["adminis\\u{AD}tration", "Phileas\\u{A0}Fogg"], query: ["de\\u{301}tective", "Fogg"], step: [NFC] });
  assert.equal(normalizeRequest(settings).text, "adminis\u00adtration\nPhileas\u00a0Fogg");
  assert.deepEqual(queriesOf(settings), ["de\u0301tective", "Fogg"]);
  assert.equal(normalize.method.name, "AnalyzeDocumentProgressive");
  assert.equal(normalize.off(settings, NOTHING), "", "the steps need no model");
});

test("run normalize refuses no query, too many queries and a text that is too long to draw, with the numbers", () => {
  const ask = (more: Record<string, string[]>) => () => normalizeRequest(lines({ text: ["a"], query: ["a"], step: [NFC], ...more }));
  assert.throws(ask({ query: [] }), { message: "there is no query: write one or more in the box" });
  const many = Array.from({ length: MOST_QUERIES + 1 }, (_, i) => `word${i}`);
  assert.throws(ask({ query: many }), { message: "there are 21 queries, and a run takes at most 20" });
  assert.equal(queriesOf(lines({ query: many.slice(1) })).length, MOST_QUERIES);
  // Characters are counted, not the halves UTF-16 splits some of them into.
  const balloon = "\u{1F388}";
  assert.equal(normalizeRequest(lines({ text: [balloon.repeat(MOST_CHARS)], query: ["a"], step: [NFC] })).text.length, 2 * MOST_CHARS);
  assert.throws(ask({ text: [balloon.repeat(MOST_CHARS + 1)] }), { message: "the text has 2001 characters, and this block draws at most 2000" });
});

test("the queries go through the steps unless the block says no, and the lesson's own choice comes first", () => {
  assert.deepEqual([{}, { "normalize-query": ["yes"] }, { "normalize-query": ["no"] }].map((s) => sameSteps(lines(s as Record<string, string[]>))), [true, true, false]);
  assert.throws(() => sameSteps(lines({ "normalize-query": ["maybe"] })), { message: "normalize-query is maybe, and it must be yes or no" });
  const first = (values: Record<string, string[]>) => {
    const pick = queryPick(lines(values));
    return pick.kind === "choice" ? pick.options.map((o) => o.value) : [];
  };
  assert.deepEqual([first({}), first({ "normalize-query": ["no"] })], [["yes", "no"], ["no", "yes"]]);
});

test("run normalize sends the text and then each query with the text's steps, or the text alone when the queries stay as typed", async () => {
  const values = { text: ["Phileas Fogg"], query: ["Fogg", "a\\u{300}"], step: [NFC, FOLD] };
  const both = server();
  const settings = lines(values);
  const answer = await normalize.call(normalize.request(settings, both.ctx), both.ctx);
  assert.deepEqual(both.sent.map((r) => r.text), ["Phileas Fogg", "Fogg", "a\u0300"]);
  for (const r of both.sent) assert.deepEqual([r.steps, r.typedResult?.view], [[NFC, FOLD], 2]);
  assert.equal(answer, both.answers[0], "what is drawn is the answer for the text");
  const alone = server();
  await normalize.call(normalize.request(lines({ ...values, "normalize-query": ["no"] }), alone.ctx), alone.ctx);
  assert.deepEqual(alone.sent.map((r) => r.text), ["Phileas Fogg"]);
});

test("run pairs sends every word in one text with a bar between them, two for each line", async () => {
  const settings = lines({ pair: ["Vi\u1ec7t Nam | Vie\\u{323}\\u{302}t Nam", " a|b "], step: [NFC] });
  assert.deepEqual(wordsOf(settings), ["Vi\u1ec7t Nam", "Vie\u0323\u0302t Nam", "a", "b"]);
  const one = server();
  await pairs.call(pairs.request(settings, one.ctx), one.ctx);
  assert.deepEqual(one.sent.map((r) => [r.text, r.steps]), [["Vi\u1ec7t Nam | Vie\u0323\u0302t Nam | a | b", [NFC]]]);
  assert.equal(pairs.off(settings, NOTHING), "");
});

test("run pairs refuses what is not two words on one line, with the line in its sentence", () => {
  const ask = (...pair: string[]) => () => wordsOf(lines({ pair }));
  assert.throws(ask(), { message: "there is no pair: write one or more in the box, two words with a | between them" });
  for (const bad of ["Aden", "a | b | c", "a |", "| b", "|"]) assert.throws(ask("x | y", bad), { message: `"${bad}" is not a pair: write two words with one | between them` });
  // A bar in a word would part it from itself in the answer, and nfkc makes one of U+FF5C.
  for (const bad of ["a \\u{7C} b | c", "a \\u{7C} | b", "a \\u{FF5C} b | c", "a \uff5c b | c"]) assert.throws(ask("x | y", bad), { message: `"${bad}" has a bar in one of its words, and a bar is what stands between two words` });
  assert.throws(ask("a\\u{A}b | c"), { message: '"a\\u{A}b | c" has a line break in it, and a word must stay on one line' });
  assert.throws(ask(`${"a".repeat(MOST_WORD + 1)} | b`), /has 41 characters, and this block draws at most 40$/);
  assert.throws(ask(...Array.from({ length: MOST_PAIRS + 1 }, () => "a | b")), { message: "there are 21 pairs, and a run takes at most 20" });
});

test("the text of every view is read from a real graph, the text as sent first", () => {
  // The analysis crate's fixture has the text as sent and one normalized view of it.
  const views = viewTexts(new Uint8Array(readFileSync("analysis/core/tests/fixtures/document-graph.bin")));
  assert.equal(views.length, 2);
  for (const v of views) assert.ok(v.length > 0);
  assert.notEqual(views[0], views[1]);
  // Lesson 10's graph starts with its lesson's text.
  assert.ok(viewTexts(GRAPH)[0].startsWith("# Round the world in eighty days\n\nMr. Phileas Fogg left London"));
});

test("an answer that lacks its typed part, its mapping or a view is refused, and not drawn as if nothing had changed", () => {
  const final = (value: object) => create(AnalyzeProgressiveEventSchema, { event: { case: "complete", value } });
  assert.throws(() => normalizedOf(final({ graph: GRAPH }), [NFC]), { message: "the answer has no typed projection" });
  assert.throws(() => normalizedOf(final({ graph: GRAPH, typed: {} }), [NFC]), { message: "the answer has no mapping between its views" });
  const mapped = { mapping: { payload: { case: "inline", value: { views: [] } } } };
  const has = viewTexts(GRAPH).length - 1;
  assert.throws(() => normalizedOf(final({ graph: GRAPH, typed: mapped }), Array(has + 1).fill(NFC)), { message: `${has + 1} steps were asked for, and the answer has ${has} views` });
});
