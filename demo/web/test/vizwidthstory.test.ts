// The four frames of `run widths`, on the cosines the lesson's model gave.
import assert from "node:assert/strict";
import { test } from "node:test";
import { plain } from "../src/viz/sentence.js";
import { moved, widthReads, widthRows, widthStory, type WidthDoc } from "../src/viz/widthstory.js";

const HENRIETTA = "Fogg sailed from New York on the Henrietta.";
const TRAIN = "The train took Fogg across the United States.";
const DOC: WidthDoc = {
  query: "How did Fogg cross the Atlantic?",
  prefix: "Represent this sentence for searching relevant passages: ",
  docs: [HENRIETTA, TRAIN, "Passepartout packed two shirts.", "The Atlantic is an ocean."],
  columns: [
    [0.8236, 0.8311, 0.6061, 0.7249],
    [0.4603, 0.4498, 0.12, 0.2657],
    [0.5051, 0.5006, 0.1708, 0.3254],
    [0.6135, 0.6151, 0.1535, 0.2989],
  ],
};
const says = (doc: WidthDoc): string[] => widthStory(doc).map((f) => plain(f.says));

test("the winner of each setting is named with its lead, and the prompt wins by losing less", () => {
  const [one, two, three, four] = says(DOC);
  assert.ok(one.includes(`“${TRAIN}” comes first with 0.8311, 0.0075 ahead of the next.`), one);
  assert.ok(two.includes(`“${HENRIETTA}” comes first with 0.4603, 0.0105 ahead of the next.`), two);
  assert.ok(two.endsWith(`Its cosine fell, from 0.8236 to 0.4603. But “${TRAIN}” fell further, from 0.8311 to 0.4498.`), two);
  assert.ok(three.includes("still comes first with 0.5051"), three);
  assert.ok(four.includes(`“${TRAIN}” comes first with 0.6151`), four);
});

test("every frame has every passage once, in the order of that frame's cosine, with where it came from", () => {
  const frames = widthStory(DOC);
  assert.deepEqual(frames.map((f) => f.rows.map((r) => r.key)), [[1, 0, 3, 2], [0, 1, 3, 2], [0, 1, 3, 2], [1, 0, 3, 2]]);
  assert.deepEqual(frames[1].rows.map((r) => r.note), ["up from place 2", "down from place 1", "", ""]);
  assert.deepEqual(frames[0].rows.map((r) => r.note), ["", "", "", ""]);
  assert.deepEqual([moved(2, 2), moved(3, 1), moved(1, 2)], ["", "up from place 3", "down from place 1"]);
});

test("a step back to the old order moves the rows back", () => {
  const back = { ...DOC, columns: [DOC.columns[1], DOC.columns[0], DOC.columns[1], DOC.columns[1]] };
  assert.deepEqual(widthStory(back).map((f) => f.rows[0].key), [0, 1, 0, 0]);
  // Both cosines went up here, so neither of them fell.
  assert.ok(says(back)[1].endsWith(`Its cosine went from 0.4498 to 0.8311, and “${HENRIETTA}” went from 0.4603 to 0.8236.`), says(back)[1]);
});

test("a tie for first names both and gives no lead, and one passage alone has nothing to lead", () => {
  const tie = { ...DOC, docs: DOC.docs.slice(0, 2), columns: [[0.5, 0.5], [0.5, 0.4], [0.5, 0.4], [0.5, 0.4]] };
  assert.ok(says(tie)[0].endsWith(`“${HENRIETTA}” and “${TRAIN}” tie for first with 0.5000.`), says(tie)[0]);
  assert.deepEqual(widthStory(tie)[0].rows.map((r) => r.place), ["1", "1"]);
  const alone = { ...DOC, docs: [TRAIN], columns: [[0.8311], [0.4498], [0.5006], [0.6151]] };
  assert.ok(says(alone)[0].endsWith(`“${TRAIN}” comes first with 0.8311.`), says(alone)[0]);
});

test("the table and the reading line hold all four cosines and places of a passage", () => {
  assert.deepEqual(widthRows(DOC)[0], { key: 0, cells: [HENRIETTA, "0.8236 (#2)", "0.4603 (#1)", "0.5051 (#1)", "0.6135 (#2)"] });
  assert.equal(plain(widthReads(DOC, 3)), "“The Atlantic is an ocean.”: Plain 768 0.7249, place 3; Prompt 768 0.2657, place 3; Prompt 256 0.3254, place 3; Mean 768 0.2989, place 3.");
});
