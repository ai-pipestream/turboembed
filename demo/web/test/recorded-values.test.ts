import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { settingsOf } from "../src/learn/contract.js";
import { calendarExercise, ledgerExercise } from "../src/learn/recorded-values.js";

const root = "manual/recorded/values/numbers-dates-money/";
const reply = readFileSync(root + "filters-2.pb");
const query = "bets over £10,000 that end in 80 days";
const calendar = (today: string, line = query) => calendarExercise(settingsOf([], { query: [line], today: [today] }));

test("the filter recording is pinned to the query and to the reference day", () => {
  const original = calendar("1872-10-02");
  const answer = original.decode(reply);
  assert.equal(answer.freeText, "bets end");
  assert.equal(answer.filters.length, 2);
  assert.ok(original.pair(reply) !== calendar("1872-10-03").pair(reply));
  assert.throws(() => calendar("1872-10-02", "different query").decode(reply), /unrelated/);
  assert.throws(() => original.decode(new Uint8Array(0)), /Invalid recording size/);
});

test("the ledger refuses the complete stream from another exercise", async () => {
  const ledger = ledgerExercise(settingsOf([], { text: ["London, 2 October 1872."] }));
  await assert.rejects(ledger.decode(readFileSync(root + "values-1.pb.gz")), /Unexpected event/);
});
