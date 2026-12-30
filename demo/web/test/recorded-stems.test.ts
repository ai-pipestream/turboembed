import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fromBinary, toBinary } from "@bufbuild/protobuf";
import { BinaryReader, BinaryWriter } from "@bufbuild/protobuf/wire";
import { AnalyzeQueryResponseSchema } from "../src/gen/turbo_analyze_query_pb.js";
import { settingsOf } from "../src/learn/contract.js";
import { stemExercise } from "../src/learn/recorded-stems.js";

const answer = readFileSync("manual/recorded/text/stems-lemmas-stopwords/stems-4.pb");
const hamlet = (query = "to be or not to be", language = "en") => stemExercise(settingsOf([], {
  text: ["To be, or not to be, that is the question."], query: [query], language: [language],
}));

test("the six search words are stopwords even though the text has one word to keep", () => {
  const block = hamlet();
  const doc = block.decode(answer);
  assert.deepEqual(doc.words.filter((w) => !w.stop).map((w) => w.stem), ["question"]);
  assert.equal(doc.asked.length, 6);
  assert.ok(doc.asked.every((w) => w.stop));
  assert.notEqual(block.pair(answer), hamlet(undefined, "fr").pair(answer));
  assert.throws(() => hamlet("question").decode(answer), /Unexpected text/);
});

test("the two replies belong together, with a stem for each folded word", () => {
  const block = hamlet();
  const reader = new BinaryReader(answer);
  const text = reader.bytes();
  const search = reader.bytes();
  assert.throws(() => block.decode(new BinaryWriter().bytes(search).bytes(text).finish()), /Unexpected text/);
  assert.throws(() => block.decode(new BinaryWriter().bytes(text).finish()));
  assert.throws(() => block.decode(new BinaryWriter().bytes(text).bytes(search).bytes(search).finish()), /Extra recorded/);
  const partial = fromBinary(AnalyzeQueryResponseSchema, search);
  partial.fields.find((f) => f.field === "folded")!.bm25Terms.pop();
  assert.throws(() => block.decode(new BinaryWriter().bytes(text).bytes(toBinary(AnalyzeQueryResponseSchema, partial)).finish()), /mismatched/);
});
