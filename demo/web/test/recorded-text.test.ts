// The same source can have multiple views and three possible offset units.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { settingsOf } from "../src/learn/contract.js";
import { textExercise } from "../src/learn/recorded-text.js";
import { viewDoc } from "../src/learn/viewdoc.js";

const root = "manual/recorded/start/views-and-offsets/";

test("the recorded units are part of the result, even with identical source text", async () => {
  const text = ["Fogg paid £2,000 for Kiouni 🐘. フォッグ氏は象を買った。"];
  const answer = readFileSync(root + "offsets-2.pb.gz");
  const offsets = (unit: string) => textExercise("offsets", settingsOf([], { text, offsets: [unit] }));
  await offsets("utf16").decode(answer);
  for (const unit of ["utf8", "code-point"]) {
    await assert.rejects(offsets(unit).decode(answer), /offset unit/);
  }
});

test("a recorded view has both source and normalized words", async () => {
  const source = new TextDecoder().decode(readFileSync("manual/start/views-and-offsets.md"));
  const text = source.split("\n").filter((s) => s.startsWith("text: ")).slice(0, 3).map((s) => s.slice(6));
  const answer = readFileSync(root + "views-1.pb.gz");
  const read = (fold: string) => textExercise("views", settingsOf([], { text, fold: [fold] }));
  const doc = viewDoc(await read("no").decode(answer));
  assert.equal(doc.words[0].text, "Passepartout");
  assert.equal(doc.words[0].sent, "Passe\u00adpar\u00adtout");
  await assert.rejects(read("yes").decode(answer), /view/);
});

test("the telegram carries all six query streams in order", async () => {
  const source = new TextDecoder().decode(readFileSync("manual/text/normalization.md")).split("turbo run normalize\n")[1].split("caption:")[0];
  const lines = (key: string) => source.split("\n").filter((s) => s.startsWith(key + ": ")).map((s) => s.slice(key.length + 2));
  const query = lines("query");
  const block = (queries: string[], same = "yes") => textExercise("normalize", settingsOf([], {
    text: lines("text"), step: lines("step"), query: queries, "normalize-query": [same],
  }));
  const answer = readFileSync("manual/recorded/text/normalization/normalize-1.pb.gz");
  const original = block(query);
  assert.equal(original.requests.length, 7);
  await original.decode(answer);
  const reversed = block([...query].reverse());
  assert.notEqual(reversed.pair(answer), original.pair(answer));
  await assert.rejects(reversed.decode(answer), /Unexpected event/);
  await assert.rejects(block(query.slice(1)).decode(answer), /Unexpected event/);
  await assert.rejects(block(query, "no").decode(answer), /Extra recorded events/);
});

test("the Japanese subwords name their own model, even with identical text and offsets", async () => {
  const source = new TextDecoder().decode(readFileSync("manual/text/tokens-sentences-subwords.md"));
  const text = source.split("turbo run tokens\n")[2].split("text: ")[1].split("\n")[0];
  const answer = readFileSync("manual/recorded/text/tokens-sentences-subwords/tokens-2.pb.gz");
  const block = (model: string) => textExercise("tokens", settingsOf([], { model: [model], text: [text] }));
  await block("potion-multilingual-128M").decode(answer);
  await assert.rejects(block("potion-base-8M").decode(answer), /subword model/);
});
