// The frames of `run drift`: the list stays, the pile beside it grows.
import assert from "node:assert/strict";
import { test } from "node:test";
import { agrees, driftReads, driftRows, driftStory, marked, pile, used, type Arrival, type DriftDoc, type Stemmed } from "../src/viz/driftstory.js";
import { plain } from "../src/viz/sentence.js";

/** The words of a line; a word whose stem differs is given as [word, stem]. */
function words(text: string, stems: Record<string, string> = {}): Stemmed[] {
  let start = 0;
  return text.split(" ").map((word) => {
    const w = { text: word, stem: stems[word] ?? word, start };
    start += word.length + 1;
    return w;
  });
}
const arrival = (text: string, outside: string[], ratio: number, stems = {}): Arrival => ({ text, outside, ratio, words: words(text, stems) });
const DOC: DriftDoc = {
  list: words("a blue flew had hill kite long over red tail the"),
  lines: 2,
  arrivals: [
    arrival("the red kite had a long tail", [], 0),
    arrival("the train left the station at noon", ["at", "left", "noon", "station", "train"], 5 / 7),
    arrival("the train crossed the river", ["cross", "river", "train"], 3 / 5, { crossed: "cross" }),
  ],
};

test("each frame lets one more document in, and the ones to come keep their rows", () => {
  const frames = driftStory(DOC);
  assert.deepEqual(frames.map((f) => f.rows.map((r) => r.score)), [["", "", ""], ["0.0%", "", ""], ["0.0%", "71.4%", ""], ["0.0%", "71.4%", "60.0%"]]);
  assert.equal(plain(frames[0].says), "The list has 11 words, learned from 2 lines. It stays like this from now on. No document has come in yet.");
  assert.equal(plain(frames[1].says), "“the red kite had a long tail”. All 7 words are on the list. The reading is 0.0%.");
  assert.ok(plain(frames[3].says).endsWith("3 of its 5 words aren't on the list, so the reading is 60.0%. “train” was here before, and still isn't on the list."), plain(frames[3].says));
});

test("a word is marked by its stem, as the report names it", () => {
  assert.deepEqual(marked(DOC.arrivals[2]).filter((w) => w.mark).map((w) => w.text), ["train", "crossed", "river"]);
  assert.equal(marked(DOC.arrivals[2]).map((w) => w.text).join(""), DOC.arrivals[2].text);
  assert.ok(DOC.arrivals.every(agrees));
  assert.ok(!agrees({ ...DOC.arrivals[2], ratio: 0.8 }), "marks that do not add up to the report are noticed");
  assert.ok(!agrees({ ...DOC.arrivals[0], words: [] }));
});

test("a repeated outside word counts each time in the reading and once in the pile", () => {
  const twice = arrival("a train and a train", ["and", "train"], 3 / 5);
  assert.ok(agrees(twice));
  assert.deepEqual(pile({ ...DOC, arrivals: [twice] }, 1), [{ stem: "and", first: 0 }, { stem: "train", first: 0 }]);
});

test("the pile remembers which document brought a word first", () => {
  assert.deepEqual(pile(DOC, 0), []);
  assert.deepEqual(pile(DOC, 3).filter((p) => p.stem === "train" || p.stem === "river"), [{ stem: "train", first: 1 }, { stem: "river", first: 2 }]);
  assert.deepEqual([...used(DOC, 1)], ["the"]);
  assert.equal(used(DOC, -1).size, 0);
});

test("a document with nothing in common, the reading line and the table", () => {
  const lost: DriftDoc = { ...DOC, arrivals: [arrival("trains leave", ["leav", "train"], 1, { trains: "train", leave: "leav" })] };
  assert.equal(plain(driftStory(lost)[1].says), "“trains leave”. None of its 2 words is on the list, so the reading is 100.0%.");
  assert.equal(plain(driftReads(DOC, 2)), "Report 3. 60.0% outside, 3 of 5 words. Terms: cross, river, train.");
  assert.deepEqual(driftRows(DOC)[0].cells, ["1", "the red kite had a long tail", "(none)", "0.0%"]);
});
