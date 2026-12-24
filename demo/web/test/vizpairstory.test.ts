// The frames, the sentences and the table of `run pairs`
// (viz/pairstory.ts) with no page, on the server's own answer for the
// lesson's pairs.

import { test } from "node:test";
import assert from "node:assert/strict";
import { APART, difference, equalIn, pairCell, pairDoc, pairReads, pairSays, pairsLine, pairStory } from "../src/viz/pairstory.js";
import { plain } from "../src/viz/sentence.js";

const STEPS = ["turbo:normalize:nfc", "turbo:normalize:nfkc", "turbo:normalize:case-fold"];
const VIEWS = [
  ["Vi\u1ec7t Nam", "Vie\u0323\u0302t Nam", "\uff18\uff10\u65e5\u9593", "80\u65e5\u9593", "10\u00b2", "102", "Stra\u00dfe", "STRASSE", "\u03c6\u03c9\u03c2", "\u03a6\u03a9\u03a3", "\u0130STANBUL", "istanbul", "r\u00e9sum\u00e9", "resume", "l\u2019Inde", "l'Inde"],
  ["Vi\u1ec7t Nam", "Vi\u1ec7t Nam", "\uff18\uff10\u65e5\u9593", "80\u65e5\u9593", "10\u00b2", "102", "Stra\u00dfe", "STRASSE", "\u03c6\u03c9\u03c2", "\u03a6\u03a9\u03a3", "\u0130STANBUL", "istanbul", "r\u00e9sum\u00e9", "resume", "l\u2019Inde", "l'Inde"],
  ["Vi\u1ec7t Nam", "Vi\u1ec7t Nam", "80\u65e5\u9593", "80\u65e5\u9593", "102", "102", "Stra\u00dfe", "STRASSE", "\u03c6\u03c9\u03c2", "\u03a6\u03a9\u03a3", "\u0130STANBUL", "istanbul", "r\u00e9sum\u00e9", "resume", "l\u2019Inde", "l'Inde"],
  ["vi\u1ec7t nam", "vi\u1ec7t nam", "80\u65e5\u9593", "80\u65e5\u9593", "102", "102", "strasse", "strasse", "\u03c6\u03c9\u03c3", "\u03c6\u03c9\u03c3", "i\u0307stanbul", "istanbul", "r\u00e9sum\u00e9", "resume", "l\u2019inde", "l'inde"],
];
const docOf = (steps: string[], views: string[][]) => pairDoc({ steps, texts: views.map((v) => v.join(APART)), edits: [] });
const lesson = docOf(STEPS, VIEWS);

test("each pair of the lesson is equal from its own step on, and three never are", () => {
  assert.deepEqual(lesson.pairs.map((p) => p.equalAt), [1, 2, 2, 3, 3, -1, -1, -1]);
  assert.deepEqual(lesson.names.map((_, k) => equalIn(lesson, k).length), [0, 1, 3, 5]);
  assert.equal(pairsLine(lesson), "The server answered: 5 of the 8 pairs are equal after the last step.");
});

test("a word that a step leaves nothing of is an empty word, until the spaces around it are tidied up and the words can't be told apart", () => {
  const steps = ["turbo:normalize:invisible", "turbo:normalize:whitespace"];
  const emptied = pairDoc({ steps: steps.slice(0, 1), texts: ["\u200b | b", " | b"], edits: [] });
  assert.deepEqual([emptied.pairs[0].a.texts, emptied.pairs[0].a.bytes], [["\u200b", ""], [3, 0]]);
  assert.throws(() => pairDoc({ steps, texts: ["\u200b | b", " | b", "| b"], edits: [] }), /a step left nothing of a word, so the pairs can't be told apart after whitespace: 2 words were sent, and 1 came back/);
});

test("the frames say which pairs each step makes equal", () => {
  assert.deepEqual(
    pairStory(lesson).map((f) => plain(f.says)),
    [
      `These are the 8 pairs as you sent them. No pair has the same bytes on both sides. "Vi\u1ec7t Nam" looks the same twice, but it is 10 bytes on the left and 12 on the right.`,
      `The step nfc makes 1 pair equal: "Vi\u1ec7t Nam" and "Vie\u0323\u0302t Nam". That makes 1 of 8.`,
      `The step nfkc makes 2 more pairs equal: "\uff18\uff10\u65e5\u9593" and "80\u65e5\u9593", then "10\u00b2" and "102". That makes 3 of 8.`,
      `The step case-fold makes 2 more pairs equal: "Stra\u00dfe" and "STRASSE", then "\u03c6\u03c9\u03c2" and "\u03a6\u03a9\u03a3". That makes 5 of 8. The other 3 pairs stay different.`,
    ],
  );
});

test("of more than three pairs that a step makes equal, the sentence names two", () => {
  const four = docOf(["turbo:normalize:case-fold"], [["A", "a", "B", "b", "C", "c", "D", "d"], ["a", "a", "b", "b", "c", "c", "d", "d"]]);
  assert.equal(plain(pairStory(four)[1].says), `The step case-fold makes 4 pairs equal: "A" and "a", "B" and "b", then 2 others. That makes 4 of 4.`);
});

test("a step that changes nothing says so, and a pair that is equal as sent is said to be", () => {
  const same = docOf(["turbo:normalize:nfc"], [["Aden", "Aden"], ["Aden", "Aden"]]);
  assert.deepEqual(pairStory(same).map((f) => plain(f.says)), ["This is the pair as you sent it. Both sides have the same bytes.", "The step nfc makes no other pair equal. It is still 1 of 1."]);
  assert.equal(pairSays(same, 0, 0), "equal as sent");
  assert.equal(plain(pairReads(same, 0, 1)), `Both are "Aden" in this view, 4 bytes long. You sent them equal.`);
});

test("the difference of two words is what each has where the other has something else, or the first such place when there is much of it", () => {
  assert.equal(difference("Vi\u1ec7t Nam", "Vie\u0323\u0302t Nam"), 'The left has "\u1ec7" (U+1EC7) where the right has "e\u0323\u0302" (U+0065 U+0323 U+0302).');
  assert.equal(difference("i\u0307stanbul", "istanbul"), "The left has a combining dot above (U+0307) that the right doesn't have.");
  assert.equal(difference("mandat", "man\u00addat"), "The right has a soft hyphen (U+00AD) that the left doesn't have.");
  assert.equal(difference("r\u00e9sum\u00e9", "resume"), 'The left has "\u00e9" (U+00E9) where the right has "e" (U+0065).');
  assert.equal(difference("\uff18\uff10\u65e5", "80\u65e5"), 'The left has "\uff18\uff10" (U+FF18 U+FF10) where the right has "80" (U+0038 U+0030).');
  assert.equal(difference("Stra\u00dfe", "STRASSE"), 'The first difference is at character 2: "t" (U+0074) on the left, "T" (U+0054) on the right.');
});

test("the reading line has the bytes of both words and their difference, until they are equal", () => {
  assert.equal(plain(pairReads(lesson, 2, 0)), '4 bytes on the left, 3 on the right. The left has "\u00b2" (U+00B2) where the right has "2" (U+0032).');
  assert.equal(plain(pairReads(lesson, 2, 2)), 'Both are "102" in this view, 3 bytes long. nfkc made them equal.');
  assert.equal(plain(pairReads(lesson, 3, 0)), '7 bytes on both sides, but not the same ones. The first difference is at character 2: "t" (U+0074) on the left, "T" (U+0054) on the right.');
  assert.equal(plain(pairReads(lesson, 3, 3)), 'Both are "strasse" in this view, 7 bytes long. case-fold made them equal.');
  assert.equal(plain(pairReads(lesson, 5, 3)), "10 bytes on the left, 8 on the right. The left has a combining dot above (U+0307) that the right doesn't have.");
});

test("a word of one byte is 1 byte, and two of one length that look the same are not told apart by it", () => {
  const one = docOf(["turbo:normalize:case-fold"], [["a", "A"], ["a", "a"]]);
  assert.equal(plain(pairReads(one, 0, 0)), '1 byte on both sides, but not the same one. The left has "a" (U+0061) where the right has "A" (U+0041).');
  assert.equal(plain(pairReads(one, 0, 1)), 'Both are "a" in this view, 1 byte long. case-fold made them equal.');
  const twins = docOf(["turbo:normalize:nfc"], [["e\u0323\u0302", "e\u0302\u0323"], ["\u1ec7", "\u1ec7"]]);
  assert.equal(plain(pairStory(twins)[0].says), 'This is the pair as you sent it. The two sides have different bytes. "e\u0323\u0302" looks the same twice, but its 5 bytes are not the same on both sides.');
});

test("words written from right to left are set apart in a sentence", () => {
  const doc = docOf(["turbo:normalize:invisible"], [["\u05d0\u00ad\u05d1", "\u05d0\u05d1"], ["\u05d0\u05d1", "\u05d0\u05d1"]]);
  assert.equal(plain(pairStory(doc)[1].says), 'The step invisible makes 1 pair equal: "\u2068\u05d0\u00ad\u05d1\u2069" and "\u2068\u05d0\u05d1\u2069". That makes 1 of 1.');
});

test("a row and a cell say how a pair stands in a view", () => {
  assert.deepEqual([0, 1, 2, 3].map((k) => pairSays(lesson, 1, k)), ["different", "different", "equal since nfkc", "equal since nfkc"]);
  assert.equal(pairSays(lesson, 6, 3), "never equal");
  assert.deepEqual([0, 1, 2, 3].map((k) => pairCell(lesson.pairs[1], k)), ["12 and 8", "12 and 8", "both 8", "both 8"]);
  assert.deepEqual([0, 3].map((k) => pairCell(lesson.pairs[3], k)), ["7 and 7", "both 7"]);
});
