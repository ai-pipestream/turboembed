// The two frames of `run distill`: the teacher reads an order, the table
// has a bag. The teacher and the 16-number table gave these cosines.
import assert from "node:assert/strict";
import { test } from "node:test";
import { bag, common, distillReads, distillRows, distillStory, twins, type DistillDoc } from "../src/viz/distillstory.js";
import { plain } from "../src/viz/sentence.js";

const TEXTS = ["Dogs chase cats.", "Cats chase dogs.", "Dogs chase trains.", "The train left at noon."];
const DOC: DistillDoc = {
  texts: TEXTS,
  pieces: [["dogs", "chase", "cats", "."], ["cats", "chase", "dogs", "."], ["dogs", "chase", "trains", "."], ["the", "train", "left", "at", "noon", "."]],
  teacher: [0.987, 0.664, 0.074],
  table: [1, 0.855, 0.051],
  widths: [384, 16],
};

test("the same pieces in another order are one bag, and the table cannot tell them apart", () => {
  assert.deepEqual(bag(DOC.pieces[0]), bag(DOC.pieces[1]));
  assert.deepEqual(twins(DOC), [1]);
  const [teacher, table] = distillStory(DOC);
  assert.ok(plain(teacher.says).endsWith("For “Dogs chase cats.” it puts “Cats chase dogs.” closest, with 0.987."), plain(teacher.says));
  assert.ok(plain(table.says).includes("“Cats chase dogs.” has the same pieces as the first line, so the average is the same and the cosine is 1.000. Who did what is gone."), plain(table.says));
  assert.ok(plain(table.says).endsWith("“Dogs chase trains.” comes closer, from 0.664 to 0.855."), plain(table.says));
  assert.deepEqual(table.rows.filter((r) => r.told).map((r) => r.key), [1]);
});

test("a line that is the first one again is no twin, and without a twin the frame says so", () => {
  const again = { ...DOC, texts: [TEXTS[0], TEXTS[0], ...TEXTS.slice(2)], pieces: [DOC.pieces[0], DOC.pieces[0], ...DOC.pieces.slice(2)] };
  assert.deepEqual(twins(again), []);
  assert.ok(plain(distillStory(again)[1].says).includes("No other line has the same pieces as the first."));
});

test("a piece counts as shared as often as the first line has it", () => {
  const doc = { ...DOC, pieces: [["the", "cat", "."], ["the", "the", "cat"]] };
  assert.deepEqual(common(doc, 1), [true, true, false]);
  assert.deepEqual(common(DOC, 2), [true, true, true, false]);
});

test("the table and the reading lines", () => {
  assert.deepEqual(distillRows(DOC)[1], { key: 2, cells: ["Dogs chase trains.", "0.664", "0.855"] });
  assert.equal(plain(distillReads(DOC, 0)), "“Dogs chase cats.” is the line the others are compared with.");
  assert.equal(plain(distillReads(DOC, 2)), "“Dogs chase trains.”: 0.664 for the teacher and 0.855 for the table. 3 of its 4 pieces are in the first line.");
});
