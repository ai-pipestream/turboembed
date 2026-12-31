// The three frames of `run search`, for both ways to join the two lists.
import assert from "node:assert/strict";
import { test } from "node:test";
import { plain } from "../src/viz/sentence.js";
import { placeIn, searchReads, searchRows, searchStory, type Hit, type SearchDoc } from "../src/viz/searchstory.js";

const hit = (id: string, text: string, words: number, phrase: number): Hit => ({ id, text, words, phrase, score: words + phrase, found: { words: [{ text }], phrase: [{ text, mark: phrase > 0 }] } });
/** What the server sent for the lesson's four documents; the fourth matches nothing. */
const ADDED: SearchDoc = {
  terms: ["red", "kite"], ranks: false, documents: 3,
  hits: [hit("doc-1", "A red kite circled the hill.", 0.245624, 0.245624), hit("doc-2", "The kite was red.", 0.29136, 0), hit("doc-3", "A red fox slept.", 0.06446, 0)],
};
const RANKS: SearchDoc = { ...ADDED, ranks: true, hits: [hit("doc-1", "A red kite circled the hill.", 1 / 62, 1 / 61), hit("doc-2", "The kite was red.", 1 / 61, 0), hit("doc-3", "A red fox slept.", 1 / 63, 0)] };
const says = (doc: SearchDoc): string[] => searchStory(doc).map((f) => plain(f.says));

test("the scores are added: the phrase lifts doc-1 over doc-2, and the rows move only in the last frame", () => {
  const frames = searchStory(ADDED);
  assert.deepEqual(frames.map((f) => f.rows.map((r) => r.tag)), [["doc-2", "doc-1", "doc-3"], ["doc-2", "doc-1", "doc-3"], ["doc-1", "doc-2", "doc-3"]]);
  assert.deepEqual(frames.map((f) => f.rows.map((r) => r.place)), [["1", "2", "3"], ["", "", ""], ["1", "2", "3"]]);
  assert.ok(says(ADDED)[1].endsWith("Only doc-1 has it, and gets 0.24562 more."), says(ADDED)[1]);
  assert.ok(says(ADDED)[2].endsWith("doc-1 passes doc-2, 0.49125 to 0.29136."), says(ADDED)[2]);
  assert.deepEqual(frames[2].rows.filter((r) => r.told).map((r) => r.tag), ["doc-1", "doc-2"]);
});

test("the places are added: each share says which place it is for", () => {
  assert.deepEqual([placeIn(1 / 61), placeIn(1 / 62), placeIn(Math.fround(1 / 63))], [1, 2, 3]);
  const [one, two] = searchStory(RANKS);
  assert.ok(says(RANKS)[0].includes("first place is worth 1 / 61, second 1 / 62"), says(RANKS)[0]);
  assert.equal(one.rows[0].note, "words: place 1, so 1 / (60 + 1) = 0.01639");
  assert.equal(two.rows[0].note, "words: place 1, so 1 / (60 + 1) = 0.01639; phrase: not in this list");
  assert.equal(plain(searchReads(RANKS, 0)), "doc-1, “A red kite circled the hill.”: 0.01613 for place 2 from the words and 0.01639 for place 1 from the phrase. Together 0.03252.");
});

test("without the phrase nothing passes, and documents that match nothing are counted", () => {
  const none = { ...ADDED, documents: 5, hits: ADDED.hits.map((h) => ({ ...h, phrase: 0, score: h.words })) };
  const [one, two, three] = says(none);
  assert.ok(one.endsWith("2 documents match nothing and are left out."), one);
  assert.ok(two.endsWith("No document has it, so no score changes."), two);
  assert.ok(three.endsWith("doc-2 is first with 0.29136."), three);
  assert.ok(searchStory(none).every((f) => f.rows.every((r) => !r.told)));
  assert.ok(says({ ...RANKS, hits: RANKS.hits.map((h) => ({ ...h, phrase: 0, score: h.words })) })[1].endsWith("nobody gets a second share."));
});

test("equal totals share the first place", () => {
  const tie = { ...ADDED, hits: [hit("a", "red kite", 0.2, 0.1), hit("b", "kite red", 0.3, 0)] };
  tie.hits[0].score = tie.hits[1].score;
  assert.deepEqual(searchStory(tie)[2].rows.map((r) => r.place), ["1", "1"]);
  assert.ok(says(tie)[2].endsWith("a and b are first with 0.30000."), says(tie)[2]);
});

test("the table has a row for each document in the order of the answer", () => {
  assert.deepEqual(searchRows(ADDED).map((r) => r.cells[0]), ["doc-1", "doc-2", "doc-3"]);
  assert.deepEqual(searchRows(ADDED)[1].cells, ["doc-2", "The kite was red.", "0.29136", "0.00000", "0.29136"]);
});
