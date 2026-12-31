// The three frames of `run answers`, on the lesson's two questions.
import assert from "node:assert/strict";
import { test } from "node:test";
import { answerReads, answerRows, answerStory, spanned, type Answered } from "../src/viz/answerstory.js";
import { plain } from "../src/viz/sentence.js";

const LOST = "The red kite was lost on Tuesday.";
const FOUND = "Mina found the red kite under the footbridge.";
const NOON = "The red train left at noon.";
const item = (id: string, input: number, text: string, score: number, span: Answered["span"] = null): Answered => ({ id, input, text, score, span });
/** Where was the kite found? */
const WHERE = [item("p2", 1, FOUND, 0.99954, { start: 24, end: 44 }), item("p1", 0, LOST, 0.84891), item("p3", 2, NOON, 0.00007)];
/** A question no passage answers. */
const NOBODY = [item("p1", 0, LOST, 0.99865), item("p2", 1, FOUND, 0.99259), item("p3", 2, NOON, 0.00036)];
const says = (items: Answered[]): string[] => answerStory(items).map((f) => plain(f.says));

test("sent, ranked, answered: p2 comes up to first, and a high score is no answer", () => {
  const frames = answerStory(WHERE);
  assert.deepEqual(frames.map((f) => f.rows.map((r) => r.tag)), [["p1", "p2", "p3"], ["p2", "p1", "p3"], ["p2", "p1", "p3"]]);
  assert.deepEqual(frames[0].rows.map((r) => r.score + r.place), ["", "", ""]);
  assert.ok(says(WHERE)[1].endsWith("p2 goes from place 2 to first with 0.99954."), says(WHERE)[1]);
  assert.ok(says(WHERE)[2].endsWith("In p2 it points to “under the footbridge”. In p1 and p3 it points to nothing: it abstains. p1 still has its score of 0.84891."), says(WHERE)[2]);
  assert.deepEqual(frames[2].rows.map((r) => r.note), ["answer: under the footbridge", "no answer in this passage", "no answer in this passage"]);
});

test("a question that no passage answers still gets a ranking", () => {
  assert.ok(says(NOBODY)[1].endsWith("p1 stays first with 0.99865."), says(NOBODY)[1]);
  assert.ok(says(NOBODY)[2].endsWith("It finds no answer in any of them."), says(NOBODY)[2]);
  assert.ok(answerStory(NOBODY)[2].rows.every((r) => !r.told));
});

test("the span counts characters, also behind one that takes two UTF-16 units", () => {
  const bike = item("p1", 0, "🚲 came home.", 1, { start: 7, end: 11 });
  assert.deepEqual(spanned(bike), [{ text: "🚲 came " }, { text: "home", mark: true }, { text: "." }]);
  assert.deepEqual(spanned({ ...bike, span: { start: 0, end: 1 } }), [{ text: "🚲", mark: true }, { text: " came home." }]);
  assert.deepEqual(answerRows([bike])[0].cells, ["p1", "🚲 came home.", "home", "7..11", "1.00000"]);
});

test("the reading line tells only what the frame has shown", () => {
  assert.equal(plain(answerReads(WHERE, 0, 0)), `p2: “${FOUND}” It has no score yet.`);
  assert.equal(plain(answerReads(WHERE, 0, 1)), "p2 has a score of 0.99954.");
  assert.equal(plain(answerReads(WHERE, 0, 2)), "p2 has a score of 0.99954. The answer model points to “under the footbridge”, characters 24 to 44.");
  assert.ok(plain(answerReads(WHERE, 1, 2)).endsWith("The answer model abstains: it found no words here that answer the question."));
});

test("two passages with one score tie for first", () => {
  const tie = [item("p1", 0, LOST, 0.9), item("p2", 1, FOUND, 0.9)];
  assert.ok(says(tie)[1].endsWith("p1 and p2 tie for first with 0.90000."), says(tie)[1]);
});
