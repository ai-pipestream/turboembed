// The frames of the `run solve` figure, with no page: every sentence the
// lesson's sample says at a budget of 64, word for word, from the token
// counts and boundary costs the development server gave for it (the
// golden table of test/vizcuts.test.ts), and the forms the sentences
// take for other texts: one candidate, a sentence over the budget, a
// tie, more than six ends, one chunk, one sentence, a count past a
// million million.

import { test } from "node:test";
import assert from "node:assert/strict";
import { budgetOf, cutsOf, plans, solve, unitsOf, type Units } from "../src/viz/cuts.js";
import { agrees, cellSays, endWord, grouped, overLong, startSays, story, sumOf, trySays, withinWords } from "../src/viz/solvestory.js";

/** The lesson's 17 sentences: tokens of each, and 400 after a paragraph's last sentence, 1000 after any other. */
const TOKENS = [15, 13, 16, 16, 7, 12, 14, 17, 7, 15, 13, 10, 8, 13, 14, 12, 11];
const COSTS = TOKENS.map((_, i) => (i === 3 || i === 7 || i === 11 ? 400 : 1000));
const SAMPLE = unitsOf(TOKENS, COSTS);

function says(u: Units, max: number): string[] {
  const s = solve(u, budgetOf(max));
  return story(s, u.cut.length, plans(u, budgetOf(max)), max).map((f) => f.says);
}

const GOLDEN_64 = [
  "The table has one entry for each sentence: the lowest cost of splitting the text from that sentence on. It is filled from the last sentence back.",
  "Only one chunk can start at the last sentence: sentence 17 by itself. Its size penalty is 430, and the text ends there. The entry for sentence 17 is 430.",
  "A chunk that starts at sentence 16 can end after sentence 16 or at the end of the text. Running to the end costs the least: a size penalty of 79, and no boundary cost. The entry for sentence 16 is 79.",
  "A chunk that starts at sentence 15 can end after sentence 15 or 16, or at the end of the text. Running to the end costs the least: a size penalty of 24, and no boundary cost. The entry for sentence 15 is 24.",
  "A chunk that starts at sentence 14 can end after sentence 14, 15 or 16, or at the end of the text. Running to the end costs the least: a size penalty of 316, and no boundary cost. The entry for sentence 14 is 316.",
  "A chunk that starts at sentence 13 can end after sentence 13, 14, 15 or 16, or at the end of the text. Running to the end costs the least: a size penalty of 660, and no boundary cost. The entry for sentence 13 is 660.",
  "A chunk that starts at sentence 12 can end after sentence 12, 13, 14, 15 or 16. Ending after 14 costs the least: 1000 for the boundary, 0 for the size and 24 for the rest, which is already in the table. The entry for sentence 12 is 1024.",
  "A chunk that starts at sentence 11 can end after sentence 11, 12, 13, 14 or 15. Ending after 12 costs the least: 400 for the boundary, 79 for the size and 660 for the rest, which is already in the table. The entry for sentence 11 is 1139.",
  "A chunk that starts at sentence 10 can end after sentence 10, 11, 12, 13 or 14. Ending after 12 costs the least: 400 for the boundary, 35 for the size and 660 for the rest, which is already in the table. The entry for sentence 10 is 1095.",
  "A chunk that starts at sentence 9 can end after sentence 9, 10, 11, 12 or 13. Ending after 12 costs the least: 400 for the boundary, 165 for the size and 660 for the rest, which is already in the table. The entry for sentence 9 is 1225.",
  "A chunk that starts at sentence 8 can end after sentence 8, 9, 10, 11 or 12. Ending after 8 costs the least: 400 for the boundary, 219 for the size and 1225 for the rest, which is already in the table. The entry for sentence 8 is 1844.",
  "A chunk that starts at sentence 7 can end after sentence 7, 8, 9 or 10. Ending after 8 costs the least: 400 for the boundary, 0 for the size and 1225 for the rest, which is already in the table. The entry for sentence 7 is 1625.",
  "A chunk that starts at sentence 6 can end after sentence 6, 7, 8 or 9. Ending after 8 costs the least: 400 for the boundary, 118 for the size and 1225 for the rest, which is already in the table. The entry for sentence 6 is 1743.",
  "A chunk that starts at sentence 5 can end after sentence 5, 6, 7, 8 or 9. Ending after 8 costs the least: 400 for the boundary, 316 for the size and 1225 for the rest, which is already in the table. The entry for sentence 5 is 1941.",
  "A chunk that starts at sentence 4 can end after sentence 4, 5, 6 or 7. Ending after 4 costs the least: 400 for the boundary, 250 for the size and 1941 for the rest, which is already in the table. The entry for sentence 4 is 2591.",
  "A chunk that starts at sentence 3 can end after sentence 3, 4, 5 or 6. Ending after 4 costs the least: 400 for the boundary, 0 for the size and 1941 for the rest, which is already in the table. The entry for sentence 3 is 2341.",
  "A chunk that starts at sentence 2 can end after sentence 2, 3, 4, 5 or 6. Ending after 4 costs the least: 400 for the boundary, 165 for the size and 1941 for the rest, which is already in the table. The entry for sentence 2 is 2506.",
  "A chunk that starts at sentence 1 can end after sentence 1, 2, 3 or 4. Ending after 4 costs the least: 400 for the boundary, 765 for the size and 1941 for the rest, which is already in the table. The entry for sentence 1 is 3106.",
  "Now read the table from the front. The best chunk from sentence 1 ends after 4, from 5 after 8, from 9 after 12, and from 13 at the end of the text. Those are the server's chunks, and 3106 is the lowest total cost there is.",
  "70 candidate chunks were enough to fill the table. There are 47,146 ways to split these 17 sentences within the budget, and none of them costs less than 3106.",
];

test("the sample at 64 says its twenty sentences, word for word", () => {
  assert.deepEqual(says(SAMPLE, 64), GOLDEN_64);
});

test("the frames run from the empty table through each start, last first, to the walk and the count", () => {
  const s = solve(SAMPLE, budgetOf(64));
  const frames = story(s, 17, plans(SAMPLE, budgetOf(64)), 64);
  assert.equal(frames.length, 20);
  assert.deepEqual(
    frames.map((f) => f.kind),
    ["empty", ...Array<string>(17).fill("start"), "walk", "count"],
  );
  assert.deepEqual(
    frames.map((f) => f.start),
    [-1, ...Array.from({ length: 17 }, (_, k) => 16 - k), -1, -1],
  );
  assert.deepEqual(
    frames.map((f) => f.filled),
    [17, ...Array.from({ length: 17 }, (_, k) => 16 - k), 0, 0],
  );
});

test("the line under the figure reads a cell once its frame has passed, and says so before", () => {
  const s = solve(SAMPLE, budgetOf(64));
  assert.equal(cellSays(s, 8, 17, 8), "From sentence 9: 5 candidate chunks. The best ends after sentence 12: 400 + 165 + 660 = 1225.");
  assert.equal(cellSays(s, 8, 17, 9), "The entry for sentence 9 is not filled in yet.");
  assert.equal(cellSays(s, 16, 17, 16), "From sentence 17: 1 candidate chunk. The best runs to the end of the text: 0 + 430 + 0 = 430.");
  const nine = s.rows[8].tries[s.rows[8].kept];
  assert.equal(sumOf(nine), "400 + 165 + 660 = 1225");
  assert.equal(endWord(nine, 17), "after 12");
  assert.equal(endWord(s.rows[12].tries[s.rows[12].kept], 17), "the end");
});

test("solve agrees with the server's chunks at 64, and not with chunks that are split or cost otherwise", () => {
  const s = solve(SAMPLE, budgetOf(64));
  const server = [
    { start: 0, end: 4, cost: 1165 },
    { start: 4, end: 8, cost: 716 },
    { start: 8, end: 12, cost: 565 },
    { start: 12, end: 17, cost: 660 },
  ];
  assert.ok(agrees(s, server));
  assert.ok(!agrees(s, server.slice(1)));
  assert.ok(!agrees(s, server.map((c, k) => (k === 2 ? { ...c, cost: 566 } : c))));
  assert.ok(!agrees(s, [{ start: 0, end: 4, cost: 1165 }, { start: 4, end: 9, cost: 1610 }, { start: 9, end: 14, cost: 1711 }, { start: 14, end: 17, cost: 24 }]));
});

test("the four paragraphs typed as one line, every boundary 1000, split after 3, 7, 10 and 14 for 4633 at 64", () => {
  const s = solve(unitsOf(TOKENS, TOKENS.map(() => 1000)), budgetOf(64));
  assert.deepEqual(cutsOf(s), [3, 7, 10, 14]);
  assert.equal(s.total, 4633);
});

test("at 30 no start has two best ends: the 10000 is reached in one way only", () => {
  const s = solve(SAMPLE, budgetOf(30));
  assert.equal(s.total, 10000);
  for (const row of s.rows) {
    const kept = row.tries[row.kept];
    assert.equal(row.tries.filter((t) => t.total === kept.total).length, 1, `from sentence ${row.start + 1}`);
  }
  assert.ok(!says(SAMPLE, 30).some((line) => line.includes("costs the same")));
});

test("a tie says which end costs the same, and that the earlier end is kept", () => {
  // Three sentences of 4 tokens at a budget of 8 (target 4): from sentence 2, splitting after it (1000) and one chunk to the end (1000 for 8 tokens) tie.
  const u = unitsOf([4, 4, 4], [1000, 1000, 0]);
  const lines = says(u, 8);
  assert.equal(
    lines[2],
    "A chunk that starts at sentence 2 can end after sentence 2 or at the end of the text. Ending after 2 costs the least: 1000 for the boundary, 0 for the size and 0 for the rest, which is already in the table. Running to the end costs the same, and the earlier end is kept. The entry for sentence 2 is 1000.",
  );
  // Two ends inside the text tie: from sentence 1, after 1 (1000 + 0 + 1000) and after 2 (1000 + 1000 + 0).
  assert.equal(
    lines[3],
    "A chunk that starts at sentence 1 can end after sentence 1 or 2. Ending after 1 costs the least: 1000 for the boundary, 0 for the size and 1000 for the rest, which is already in the table. Ending after 2 costs the same, and the earlier end is kept. The entry for sentence 1 is 2000.",
  );
  // Three ends with one total: the two that are not kept are both named.
  const three = solve(u, budgetOf(8));
  const row = { ...three.rows[0], tries: [three.rows[0].tries[0], three.rows[0].tries[1], { ...three.rows[0].tries[1], end: 3 }], kept: 0 };
  assert.match(startSays({ ...three, rows: [row, ...three.rows.slice(1)] }, 0, 3, 8), / Ending after 2 or running to the end costs the same, and the earliest end is kept\. /);
});

test("a sentence over the budget is a chunk by itself, and the frame says so", () => {
  // At 64 (target 32) the penalty of 70 tokens is floor(1000 * 38^2 / 32^2) = 1410, and of the 10 after them 472.
  const u = unitsOf([10, 70, 10], [1000, 1000, 0]);
  assert.equal(
    says(u, 64)[2],
    "Sentence 2 is a chunk by itself. It has 70 tokens, over the budget of 64, and a sentence is never split. It costs 1000 for the boundary, 1410 for the size and 472 for the rest, which is already in the table. The entry for sentence 2 is 2882.",
  );
  // The same as the last sentence of its text.
  assert.equal(
    says(unitsOf([10, 70], [1000, 0]), 64)[1],
    "Sentence 2 is a chunk by itself. It has 70 tokens, over the budget of 64, and a sentence is never split. Its size penalty is 1410, and the text ends there. The entry for sentence 2 is 1410.",
  );
});

test("where the next sentence would not fit, the frame says why there is one candidate only", () => {
  assert.equal(
    says(SAMPLE, 30)[11],
    "Sentence 7 can only be a chunk by itself: with sentence 8 it would not fit. It costs 1000 for the boundary, 4 for the size and 4766 for the rest, which is already in the table. The entry for sentence 7 is 5770.",
  );
});

test("more than six ends are counted, not listed", () => {
  const ten = unitsOf(Array<number>(10).fill(1), Array<number>(10).fill(1000));
  assert.match(says(ten, 64)[10], /^A chunk that starts at sentence 1 can end in 10 places, from after sentence 1 to the end of the text\. /);
  const twelve = unitsOf(Array<number>(12).fill(5), Array<number>(12).fill(1000));
  assert.match(says(twelve, 40)[12], /^A chunk that starts at sentence 1 can end in 8 places, from after sentence 1 to after sentence 8\. /);
});

test("a walk of more than six chunks lists six and goes on to the end", () => {
  assert.equal(
    says(SAMPLE, 20)[18],
    "Now read the table from the front. The best chunk from sentence 1 ends after 1, from 2 after 2, from 3 after 3, from 4 after 4, from 5 after 6, from 7 after 7, and so on to the end of the text. Those are the server's chunks, and 16490 is the lowest total cost there is.",
  );
});

test("one chunk for the whole text: it is not split", () => {
  const lines = says(SAMPLE, 8192);
  assert.equal(lines[18], "Now read the table from the front. The best chunk from sentence 1 runs to the end of the text, so the text is not split, as on the server. 898 is the lowest total cost there is.");
  assert.equal(lines[19], "153 candidate chunks were enough to fill the table. There are 65,536 ways to split these 17 sentences within the budget, and none of them costs less than 898.");
});

test("one sentence has four frames and is always one chunk", () => {
  const lines = says(unitsOf([12], [1000]), 64);
  assert.equal(lines.length, 4);
  assert.equal(lines[1], "Only one chunk can start at the last sentence: sentence 1 by itself. Its size penalty is 390, and the text ends there. The entry for sentence 1 is 390.");
  assert.equal(lines[2], "Now read the table from the front. The best chunk from sentence 1 runs to the end of the text, so the text is not split, as on the server. 390 is the lowest total cost there is.");
  assert.equal(lines[3], "One candidate chunk was enough to fill the table. A text of one sentence is always one chunk.");
});

test("a chunk of exactly the target has a size penalty of 0, at the end of the text too", () => {
  assert.equal(says(unitsOf([32], [1000]), 64)[1], "Only one chunk can start at the last sentence: sentence 1 by itself. Its size penalty is 0, and the text ends there. The entry for sentence 1 is 0.");
  assert.match(says(unitsOf([16, 16], [1000, 0]), 64)[2], /Running to the end costs the least: a size penalty of 0, and no boundary cost\./);
});

test("large counts take separators, and past a million million are not written out", () => {
  assert.equal(grouped(47146n), "47,146");
  assert.equal(grouped(999n), "999");
  assert.equal(grouped(1000000n), "1,000,000");
  const many = unitsOf(Array<number>(45).fill(1), Array<number>(45).fill(1000));
  assert.equal(
    says(many, 8192)[47],
    `${(45 * 46) / 2} candidate chunks were enough to fill the table. There are more than a million million ways to split these 45 sentences within the budget, and none of them costs less than ${solve(many, budgetOf(8192)).total}.`,
  );
  // Two sentences over half the budget: one way, and what it costs.
  assert.match(says(unitsOf([40, 40], [1000, 0]), 64)[4], /^2 candidate chunks were enough to fill the table\. There is one way to split these 2 sentences within the budget, and it costs \d+\.$/);
});

test("with a sentence over the budget, the count says which sentence that is", () => {
  const u = unitsOf([10, 70, 10], [1000, 1000, 0]);
  const s = solve(u, budgetOf(64));
  assert.deepEqual(overLong(s), [1]);
  assert.equal(says(u, 64)[5], `${s.priced} candidate chunks were enough to fill the table. There is one way to split these 3 sentences with no chunk over the budget except sentence 2, which is over it by itself, and it costs ${s.total}.`);
  const two = solve(unitsOf([10, 70, 10, 80, 5, 5], [1000, 1000, 1000, 1000, 1000, 0]), budgetOf(64));
  assert.equal(withinWords(two), "with no chunk over the budget except sentences 2 and 4, which are over it by themselves");
  assert.equal(withinWords(solve(SAMPLE, budgetOf(64))), "within the budget");
  assert.ok(says(SAMPLE, 64)[19].endsWith("ways to split these 17 sentences within the budget, and none of them costs less than 3106."));
});

test("a candidate chunk reads its own sum: the boundary, the size and the rest", () => {
  const s = solve(SAMPLE, budgetOf(64));
  const r = s.rows[8];
  const to11 = r.tries.find((t) => t.end === 11)!;
  assert.equal(trySays(8, to11, 17, false), `Sentences 9 to 11 as a chunk: 1000 for the boundary + ${to11.piece.size} for the size + ${to11.rest} for the rest = ${to11.total}.`);
  const kept = r.tries[r.kept];
  assert.equal(trySays(8, kept, 17, true), "Sentences 9 to 12 as a chunk: 400 for the boundary + 165 for the size + 660 for the rest = 1225. This is the lowest total from sentence 9.");
  assert.equal(trySays(8, r.tries[0], 17, false), `Sentence 9 as a chunk: 1000 for the boundary + ${r.tries[0].piece.size} for the size + ${r.tries[0].rest} for the rest = ${r.tries[0].total}.`);
  const last = s.rows[16].tries[0];
  assert.equal(trySays(16, last, 17, true), "Sentence 17 as a chunk, to the end of the text: 0 for the boundary + 430 for the size + 0 for the rest = 430. This is the lowest total from sentence 17.");
  const over = solve(unitsOf([10, 70, 10], [1000, 1000, 0]), budgetOf(64)).rows[1].tries[0];
  assert.equal(trySays(1, over, 3, true), "Sentence 2 as a chunk, over the budget at 70 tokens: 1000 for the boundary + 1410 for the size + 472 for the rest = 2882. This is the lowest total from sentence 2.");
});

test("a model's own tokens in every chunk are counted in each candidate and in what fits", () => {
  // Two tokens a chunk, as a BERT-style model adds: 13 + 7 = 20 sentences' tokens fit 22, and 22 with the two do not fit 21.
  const u = unitsOf([13, 7, 9], [1000, 1000, 0]);
  const at22 = solve(u, budgetOf(22, 2));
  assert.deepEqual(at22.rows[0].tries.map((t) => t.end), [1, 2]);
  assert.equal(at22.rows[0].tries[1].piece.tokens, 22);
  assert.deepEqual(solve(u, budgetOf(21, 2)).rows[0].tries.map((t) => t.end), [1]);
  assert.equal(plans(u, budgetOf(22, 2)), 3n);
});
