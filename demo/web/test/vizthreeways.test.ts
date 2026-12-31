// The frames of `run entities` with `method: all`, on what the rules, the
// tagger and GLiNER small found in the lesson's two sentences.
import assert from "node:assert/strict";
import { test } from "node:test";
import { plain } from "../src/viz/sentence.js";
import { alone, rowsOf, waysReads, waysStory, waysTable, type Found, type Way, type WaysDoc } from "../src/viz/threeways.js";

const TEXT = "Phileas Fogg left London on October 2, 1872. In Bombay, Fogg paid £2,000 for an elephant.";
const mark = (words: string, kind: string): Found => ({ start: TEXT.indexOf(words), end: TEXT.indexOf(words) + words.length, kind });
const way = (name: string, found: Found[] | null, many = false): Way => ({ name, about: `${name}.`, many, found });
const RULES = way("Rules", [mark("October 2, 1872", "date"), mark("£2,000", "money")], true);
const TAGGER = way("Tagger", [mark("Phileas Fogg", "person")]);
const OPEN = way("Your labels", [mark("Phileas Fogg", "person"), mark("London", "city"), mark("October 2, 1872", "date"), mark("Bombay", "city"), mark("2,000", "price")]);
const DOC: WaysDoc = { text: TEXT, ways: [RULES, TAGGER, OPEN] };

test("a name that two ways find is one row, also when they disagree where it begins", () => {
  assert.deepEqual(waysTable(DOC), [
    ["Phileas Fogg", "missed", "person", "person"],
    ["London", "missed", "missed", "city"],
    ["October 2, 1872", "date", "missed", "date"],
    ["Bombay", "missed", "missed", "city"],
    ["£2,000", "money", "missed", "price, only “2,000”"],
  ]);
  assert.equal(plain(waysReads(DOC, 4)), "“£2,000”. Rules: money; Tagger: missed; Your labels: price, only “2,000”.");
});

test("a frame for each way and one that compares them", () => {
  const says = waysStory(DOC).map((f) => plain(f.says));
  assert.equal(says[0], "Rules. They find “October 2, 1872” (date) and “£2,000” (money).");
  assert.equal(says[1], "Tagger. It finds “Phileas Fogg” (person).");
  assert.equal(says[3], "5 things found, none of them by all 3. And nobody marks “Fogg” when it stands on its own.");
});

test("a server without a model for one of them says so and compares the other two", () => {
  const doc = { text: TEXT, ways: [RULES, way("Tagger", null), OPEN] };
  const says = waysStory(doc).map((f) => plain(f.says));
  assert.equal(says[1], "Tagger. This server has no model for it, so its line stays empty.");
  assert.equal(says[3], "5 things found, 2 of them by both. And nobody marks “Fogg” when it stands on its own.");
  assert.deepEqual(waysTable(doc)[0], ["Phileas Fogg", "missed", "no model", "person"]);
  assert.equal(waysStory({ text: TEXT, ways: [RULES] }).length, 1, "one way alone has nothing to compare");
  assert.equal(plain(waysStory({ text: "He walked.", ways: [way("Rules", [], true)] })[0].says), "Rules. They find nothing here.");
});

test("a second Fogg that somebody marks is not alone, and neither is one inside a longer word", () => {
  const second = TEXT.lastIndexOf("Fogg");
  assert.deepEqual(alone(DOC), { word: "Fogg", at: second });
  assert.equal(alone({ text: TEXT, ways: [way("Tagger", [mark("Phileas Fogg", "person"), { start: second, end: second + 4, kind: "person" }])] }), null);
  assert.equal(alone({ text: "Phileas Fogg met Foggerty.", ways: [way("Tagger", [{ start: 0, end: 12, kind: "person" }])] }), null);
});

test("two marks of one way inside each other are two rows", () => {
  const nested = way("Your labels", [mark("October 2, 1872", "date"), mark("1872", "year")]);
  assert.deepEqual(rowsOf({ text: TEXT, ways: [nested] }).map((r) => TEXT.slice(r.start, r.end)), ["October 2, 1872", "1872"]);
});
