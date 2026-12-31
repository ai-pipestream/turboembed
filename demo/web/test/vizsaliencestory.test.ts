// The frames of `run salience`: YAKE's phrases, and the terms of the
// sparse model with the guesses and the search of the lesson.
import assert from "node:assert/strict";
import { test } from "node:test";
import { numbersOf } from "../src/learn/runs/salience.js";
import { nameOf, phraseReads, phraseStory, right, shared, sparseStory, TERMS, termReads, termRows, type SparseDoc, type Term } from "../src/viz/saliencestory.js";
import { plain } from "../src/viz/sentence.js";

const at = (start: number, end: number) => ({ start, end });
const PHRASES = [
  { text: "express train left", score: 1, place: at(4, 22) },
  { text: "station", score: 0.6822, place: at(27, 34) },
  { text: "noon", score: 0.7537, place: at(38, 42) },
  { text: "station", score: 0.6822, place: at(73, 80) },
  { text: "river", score: 0, place: at(112, 117) },
];

test("the phrases first as they stand in the text, then by score, with one place for the two stations", () => {
  const [one, two] = phraseStory(PHRASES);
  assert.equal(plain(one.says), "YAKE kept 5 phrases, in the order of the text. “station” is there more than once, with one score.");
  assert.deepEqual(one.rows.map((r) => r.key), [0, 1, 2, 3, 4]);
  assert.equal(plain(two.says), "Now by score. “express train left” comes first with 1.0000, and “river” last with 0.0000.");
  assert.deepEqual(two.rows.map((r) => [r.key, r.place]), [[0, "1"], [2, "2"], [1, "3"], [3, "3"], [4, "5"]]);
  assert.equal(plain(phraseReads(PHRASES, 4)), "“river” has a score of 0.0000 and comes in place 5.");
});

test("one phrase is first and there is no last", () => {
  assert.equal(plain(phraseStory(PHRASES.slice(0, 1))[1].says), "Now by score. “express train left” comes first with 1.0000.");
});

const term = (id: number, name: string, weight: number, places = 0): Term => ({ id, name, weight, places: Array.from({ length: places }, (_, i) => at(i, i + 1)) });
const DOC: SparseDoc = {
  terms: [term(4671, "express", 2.3626, 2), term(2314, "river", 1.6786, 1), term(3345, "train", 1.6304, 3), term(5485, "rivers", 1.3319), term(2892, "", 0.9249), term(7115, "ferry", 0.8939), term(1996, "The", 0.4252, 5)],
  guesses: [{ word: "rivers", id: 5485 }, { word: "ferry", id: 7115 }, { word: "boat", id: 4049 }, { word: "locomotive", id: null }],
  query: "ferry",
  asked: new Map([[7115, 3.0747], [4049, 1]]),
};

test("the added terms have numbers until a guess names them, and a wrong guess names nothing", () => {
  assert.deepEqual(right(DOC).map(nameOf), ["rivers", "ferry"]);
  const [one, two, three] = sparseStory(DOC);
  assert.equal(plain(one.says), "4 pieces of the passage got a weight. “The” is there 5 times and still has one weight, 0.4252. “express” is there twice, with 2.3626.");
  assert.ok(plain(two.says).endsWith("Of 4 guesses, 2 are right: rivers and ferry."), plain(two.says));
  assert.deepEqual(two.rows.filter((r) => r.told).map((r) => r.words[0].text), ["rivers", "ferry"]);
  assert.ok(two.rows.some((r) => r.words[0].text === "number 2892"));
  assert.ok(plain(three.says).includes("add up: 2.7485. That term is not in the passage"), plain(three.says));
  assert.equal(three.rows[0].note, "0.8939 × 3.0747, added by the model");
});

test("a search finds the passage by the terms both sides have, the greatest part first", () => {
  const both = { ...DOC, query: "river ferry", asked: new Map([[7115, 1], [2314, 2]]) };
  assert.deepEqual(shared(both).map((s) => s.term.name), ["river", "ferry"]);
  assert.ok(plain(sparseStory(both)[2].says).endsWith("add up: 4.2511. “river” gives the most."), plain(sparseStory(both)[2].says));
  const nothing = { ...DOC, query: "opera", asked: new Map([[5850, 2]]) };
  assert.ok(plain(sparseStory(nothing)[2].says).endsWith("share no term, so the score is 0 and the passage isn't found."));
  assert.equal(sparseStory({ ...DOC, query: "", asked: new Map() }).length, 2);
});

test("without guesses, and with none that is right, the second frame says so", () => {
  assert.ok(plain(sparseStory({ ...DOC, guesses: [] })[1].says).endsWith("The reply has only their numbers."));
  assert.ok(plain(sparseStory({ ...DOC, guesses: [DOC.guesses[2]] })[1].says).endsWith("None of the guesses is among them."));
});

test("the list keeps its size, and the table still has every term that was named or searched", () => {
  const many = { ...DOC, terms: [...Array.from({ length: 30 }, (_, i) => term(9000 + i, "", 9 - i / 10)), ...DOC.terms] };
  assert.equal(sparseStory(many)[1].rows.length, TERMS);
  assert.ok(termRows(many).some((r) => r.cells[0] === "ferry" && r.cells[3] === "added"));
  assert.equal(plain(termReads(DOC, 2892)), "Number 2892, which nobody has named yet: weight 0.9249. It is not in the passage: the model added it.");
  assert.equal(plain(termReads(DOC, 7115)), "“ferry”, number 7115: weight 0.8939. It is not in the passage: the model added it. In the search it has 3.0747.");
});

test("a guess has a number only when it is one piece that the model knows", () => {
  // "ferry locomotives zebra", where the second word is cut in two and the third is unknown.
  const pieces = [{ id: 7115, start: 0, end: 5 }, { id: 25425, start: 6, end: 16 }, { id: 2015, start: 16, end: 17 }, { id: 100, start: 18, end: 23 }];
  assert.deepEqual(numbersOf(["ferry", "locomotives", "zebra"], pieces), [7115, null, null]);
  assert.deepEqual(numbersOf(["ferry", "boat"], pieces), [7115, null]);
});
