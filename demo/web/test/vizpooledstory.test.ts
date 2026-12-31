// The frames of `run pooled`: one window and its cuts, and two rankings
// for a block with a question. The cosines are the lesson's.
import assert from "node:assert/strict";
import { test } from "node:test";
import { askedReads, askedRows, askedStory, chunkReads, followed, pairReads, pairRows, windowStory, type Pair, type PooledDoc } from "../src/viz/pooledstory.js";
import { plain } from "../src/viz/sentence.js";

const chunk = (text: string) => ({ text, pieces: text.split(" ") });
const pair = (a: number, b: number, apart: number, together: number): Pair => ({ a, b, apart, together });
const TWINS: PooledDoc = {
  chunks: ["One two.", "Same words.", "Three four.", "Same words."].map(chunk),
  pieces: 23,
  pairs: [pair(0, 1, 0.4738, 0.7774), pair(0, 2, 0.1784, 0.5953), pair(0, 3, 0.4738, 0.7592), pair(1, 2, 0.2482, 0.7791), pair(1, 3, 1, 0.9776), pair(2, 3, 0.2482, 0.769)],
};
const says = (doc: PooledDoc): string[] => windowStory(doc).map((f) => plain(f.says));

test("the story follows the two chunks with the same words", () => {
  assert.deepEqual(followed(TWINS), { pair: 4, twins: true });
  const [one, two, three, four, five] = says(TWINS);
  assert.ok(one.endsWith("Their cosine is 1.0000."), one);
  assert.ok(two.includes("all 23 pieces in one window"), two);
  assert.ok(three.endsWith("one pass gives 4 vectors."), three);
  assert.ok(four.startsWith("Chunks 2 and 4 still have the same words") && four.endsWith("Their cosine is 0.9776 now."), four);
  assert.ok(five.includes("5 of the 6 pairs are closer than apart: chunks 1 and 3 go from 0.1784 to 0.5953."), five);
  assert.deepEqual(windowStory(TWINS).map((f) => [f.stage, f.pair]), [["apart", 4], ["window", null], ["cut", null], ["pair", 4], ["pair", 1]]);
});

test("without such a pair it follows the one that changes the most, also with two chunks", () => {
  const two: PooledDoc = { chunks: ["One.", "Two."].map(chunk), pieces: 5, pairs: [pair(0, 1, 0.2, 0.6)] };
  assert.deepEqual(followed(two), { pair: 0, twins: false });
  assert.ok(says(two)[3].startsWith("Chunks 1 and 2 went from 0.2000 to 0.6000."), says(two)[3]);
  assert.ok(says(two)[4].includes("Every pair is closer than apart"), says(two)[4]);
  const apart: PooledDoc = { ...TWINS, chunks: ["A.", "B.", "C.", "D."].map(chunk) };
  assert.equal(followed(apart).pair, 3);
});

test("the reading lines and the table name the chosen pair and chunk", () => {
  assert.equal(plain(pairReads(TWINS, 3)), "Chunks 2 and 3, “Same words.” and “Three four.”: 0.2482 apart, 0.7791 together.");
  assert.equal(plain(chunkReads(TWINS, 0)), "Chunk 1, “One two.”, is 2 pieces. Its vector is their average.");
  assert.deepEqual(pairRows(TWINS)[4], ["2 and 4", "1.0000", "0.9776"]);
});

const ASKED = { query: "What did the elephant cost?", chunks: ["Kiouni was an elephant.", "He cost two thousand pounds.", "Passepartout was a servant.", "He lost his shoes in a temple."], apart: [0.4861, 0.4051, 0.1901, 0.2218], together: [0.438, 0.5451, 0.3196, 0.405] };

test("a question: the chunk that says He comes up to first once it was read with its neighbour", () => {
  const [one, two] = askedStory(ASKED);
  assert.ok(plain(one.says).endsWith("“Kiouni was an elephant.” comes first with 0.4861."));
  assert.ok(plain(two.says).endsWith("“He cost two thousand pounds.” comes up from place 2 to first with 0.5451, and “Kiouni was an elephant.” has 0.4380."), plain(two.says));
  assert.deepEqual(two.rows.map((r) => [r.key, r.place, r.note]), [[1, "1", "up from place 2"], [0, "2", "down from place 1"], [3, "3", ""], [2, "4", ""]]);
  assert.equal(askedRows(ASKED)[1].cells[2], "0.5451 (#1)");
  assert.equal(plain(askedReads(ASKED, 1)), "Chunk 2, “He cost two thousand pounds.”: 0.4051 and place 2 apart, 0.5451 and place 1 together.");
  const still = askedStory({ ...ASKED, together: ASKED.apart });
  assert.ok(plain(still[1].says).endsWith("“Kiouni was an elephant.” still comes first, with 0.4861."));
  assert.ok(still[1].rows.every((r) => !r.told && !r.note));
});
