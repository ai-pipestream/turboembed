// The frames of the `run cuts` figure (viz/cutstory.ts) with no page:
// the six sentences for the lesson's text word for word, their variants
// for other texts, the server-only mode, the slider's sentence and what
// pointing at a sentence or a chunk reads.

import { test } from "node:test";
import assert from "node:assert/strict";
import { overheadOf, type CutDoc, type ServerChunk } from "../src/learn/cutdoc.js";
import { agrees, askedSays } from "../src/learn/runs/cuts.js";
import { budgetOf, fill, solve, unitsOf } from "../src/viz/cuts.js";
import { boundariesSay, chunkReads, chunkTokens, SECTIONS_ONLY, sentenceReads, serverOnlySays, serverReads, serverStory, sliderSays, story, structureSays, UNMATCHED_ONLY } from "../src/viz/cutstory.js";

const TOKENS = [15, 13, 16, 16, 7, 12, 14, 17, 7, 15, 13, 10, 8, 13, 14, 12, 11];

/** A text as cutDoc gives it, from token counts and the reason and cost of each boundary. */
function doc(tokens: number[], reasons: string[], costs: number[], heading = tokens.map(() => false), chunks: ServerChunk[] = []): CutDoc {
  const units = unitsOf(tokens, costs);
  return {
    sentences: tokens.map((_, i) => ({ text: i === 4 ? "His friends did not believe him." : `Sentence ${i + 1}.`, start: 0, end: 0 })),
    units,
    tokens,
    reasons,
    heading,
    chunks,
    parents: 1,
    overhead: 0,
    total: chunks.reduce((s, c) => s + c.cost, 0),
  };
}

function lesson(): CutDoc {
  const reasons = TOKENS.map((_, i) => ([3, 7, 11].includes(i) ? "paragraph" : "sentence"));
  return doc(TOKENS, reasons, reasons.map((r) => (r === "paragraph" ? 400 : 1000)));
}

const at = (d: CutDoc, max: number) => {
  const b = budgetOf(max);
  return { b, fill: fill(d.units, b), best: solve(d.units, b) };
};

test("the lesson's six frames, word for word", () => {
  const d = lesson();
  const { b, fill: f, best } = at(d, 64);
  const frames = story(d, b, f, best);
  assert.deepEqual(
    frames.map((x) => x.says),
    [
      "The text has 17 sentences and 213 tokens. Each block is one sentence, and its width is its number of tokens.",
      "A chunk may have at most 64 tokens: that is the budget. The bar above the text is that long. The mark on it is the target, 32 tokens, the size that costs nothing.",
      "Every boundary between two sentences has a cost: 400 where a paragraph ends and 1000 between two sentences of one paragraph.",
      "Greedy chunking adds sentences to a chunk until the next one would not fit, then starts a new chunk. It splits the text after sentences 4, 9 and 14. Those boundaries cost 400, 1000 and 1000.",
      "A chunk also has a size penalty. It is 0 at the target, 32 tokens, and grows with the distance from it. These chunks have 60, 57, 59 and 37 tokens, so their penalties are 765, 610, 711 and 24. With the boundary costs, the total is 4510.",
      "The server splits the text after sentences 4, 8 and 12. The boundaries cost 400 each, the size penalties are 765, 316, 165 and 660, and the total is 3106. No other way to split this text within the budget costs less.",
    ],
  );
  // Each frame adds one part to the one before.
  assert.deepEqual(
    frames.map((x) => [x.bar, x.posts, x.fill, x.costs, x.best, x.server]),
    [
      [false, false, false, false, false, false],
      [true, false, false, false, false, false],
      [true, true, false, false, false, false],
      [true, true, true, false, false, false],
      [true, true, true, true, false, false],
      [true, true, true, true, true, false],
    ],
  );
});

test("a text of one sentence has no boundary, and is one chunk", () => {
  const d = doc([20], ["paragraph"], [1000]);
  const { b, fill: f, best } = at(d, 64);
  const says = story(d, b, f, best).map((x) => x.says);
  assert.equal(says[0], "The text is one sentence with 20 tokens. The block's width is its number of tokens.");
  assert.equal(says[1], "A chunk may have at most 64 tokens: that is the budget. The bar above the text ends in an arrow, because the budget is longer than the whole text. The mark on it is the target, 32 tokens, the size that costs nothing.");
  assert.equal(says[2], "The text is one sentence, so there is no boundary to split it at.");
  assert.equal(says[3], "Greedy chunking adds sentences to a chunk until the next one would not fit. This whole text fits in one chunk, so greedy chunking does not split it.");
  assert.equal(says[4], "A chunk also has a size penalty. It is 0 at the target, 32 tokens, and grows with the distance from it. This chunk has 20 tokens, so its penalty is 140, and that is the total.");
  assert.equal(says[5], "The server makes the same chunks as greedy chunking here. No other way to split this text within the budget costs less than 140.");
});

test("one paragraph: every boundary costs the same, and the frames say so, as they do where both rows are the same", () => {
  const d = doc([10, 10, 20], ["sentence", "sentence", "paragraph"], [1000, 1000, 1000]);
  const { b, fill: f, best } = at(d, 30);
  const says = story(d, b, f, best).map((x) => x.says);
  assert.equal(says[2], "Every boundary between two sentences has a cost. In this text each one costs 1000, because the text is one paragraph.");
  assert.equal(says[3], "Greedy chunking adds sentences to a chunk until the next one would not fit, then starts a new chunk. It splits the text after sentence 2. That boundary costs 1000.");
  assert.equal(says[5], `The server makes the same chunks as greedy chunking here. No other way to split this text within the budget costs less than ${best.total}.`);
  // Two sentences have one boundary, in one paragraph or between two; a paragraph a sentence has one at each.
  assert.equal(boundariesSay(doc([10, 10], ["sentence", "paragraph"], [1000, 1000])), "Every boundary between two sentences has a cost. This text has one, and it costs 1000, because the text is one paragraph.");
  assert.equal(boundariesSay(doc([10, 10], ["paragraph", "paragraph"], [400, 400])), "Every boundary between two sentences has a cost. This text has one, and it costs 400, because a paragraph ends there.");
  assert.equal(boundariesSay(doc([10, 10, 10], ["paragraph", "paragraph", "paragraph"], [400, 400, 400])), "Every boundary between two sentences has a cost. In this text each one costs 400, because a paragraph ends at each.");
  // A heading and one sentence under it: the cost alone, since the reading of the heading says why.
  assert.equal(boundariesSay(doc([4, 10], ["paragraph", "paragraph"], [4400, 1000], [true, false])), "Every boundary between two sentences has a cost. This text has one, and it costs 4400.");
});

test("more than six splits are counted, not listed, and so are the penalties of more than six chunks", () => {
  const d = lesson();
  const { b, fill: f, best } = at(d, 20);
  const says = story(d, b, f, best).map((x) => x.says);
  assert.equal(says[3], "Greedy chunking adds sentences to a chunk until the next one would not fit, then starts a new chunk. It splits the text in 14 places. Together those boundaries cost 12800.");
  assert.equal(says[4], "A chunk also has a size penalty. It is 0 at the target, 10 tokens, and grows with the distance from it. The penalties of these 15 chunks add up to 3890. With the boundary costs, the total is 16690.");
  assert.equal(says[5], "The server splits the text in 15 places. The boundaries cost 13200, the size penalties add up to 3290, and the total is 16490. No other way to split this text within the budget costs less.");
});

test("headings and sections: their boundary costs and their readings", () => {
  const tokens = [10, 2, 10, 10];
  const d = doc(tokens, ["section", "paragraph", "sentence", "paragraph"], [0, 4400, 1000, 1000], [false, true, false, false]);
  assert.equal(boundariesSay(d), "Every boundary between two sentences has a cost: 0 where a section ends, 1000 between two sentences of one paragraph and 4400 after a heading.");
  assert.equal(sentenceReads(d, 1), 'Sentence 2: "Sentence 2." 2 tokens. The boundary after it costs 4400: it is a heading, and a heading stays with its text.');
  assert.equal(sentenceReads(d, 0), 'Sentence 1: "Sentence 1." 10 tokens. The boundary after it costs 0: a section ends there.');
  // The two kinds a Markdown text seldom shows on their own.
  const rare = doc([10, 10, 10, 10], ["heading", "item", "sentence", "paragraph"], [100, 600, 1000, 1000]);
  assert.equal(boundariesSay(rare), "Every boundary between two sentences has a cost: 100 before a heading, 600 where a list item or a table row ends and 1000 between two sentences of one paragraph.");
  assert.equal(sentenceReads(rare, 0), 'Sentence 1: "Sentence 1." 10 tokens. The boundary after it costs 100: a heading follows.');
  assert.equal(sentenceReads(rare, 1), 'Sentence 2: "Sentence 2." 10 tokens. The boundary after it costs 600: a list item or a table row ends there.');
});

test("where the page's calculation does not cover the text, the frames end with the server's own chunks", () => {
  const chunks: ServerChunk[] = [
    { start: 0, end: 4, tokens: 60, cost: 1165, reason: "document_start", over: false },
    { start: 4, end: 8, tokens: 50, cost: 716, reason: "paragraph", over: false },
    { start: 8, end: 12, tokens: 45, cost: 165, reason: "paragraph", over: false },
    { start: 12, end: 18, tokens: 60, cost: 765, reason: "section", over: false },
  ];
  const d = { ...lesson(), chunks };
  const frames = serverStory(d, budgetOf(64));
  assert.equal(frames.length, 4);
  assert.equal(frames[3].says, "The page's own calculation does not give the server's chunks for this text, so this figure shows only the server's. The text is split after sentences 4, 8 and 12, for a total cost of 2811.");
  assert.ok(frames[3].server && !frames[3].fill && !frames[3].best);
  // A text of two sections or more: the server splits each one separately, and the frame says so.
  assert.equal(serverStory({ ...d, parents: 2 }, budgetOf(64))[3].says, "This text has more than one section. The server splits each section separately, so this figure shows only the server's chunks. The text is split after sentences 4, 8 and 12, for a total cost of 2811.");
  assert.equal(serverOnlySays({ parents: 3 }), SECTIONS_ONLY);
  assert.equal(serverOnlySays({ parents: 1 }), UNMATCHED_ONLY);
  assert.equal(structureSays({ parents: 1, chunks: chunks.slice(0, 1) }), `${UNMATCHED_ONLY} The whole text is one chunk, with a cost of 1165.`);
  assert.equal(structureSays({ parents: 2, chunks: Array.from({ length: 9 }, () => chunks[0]) }), `${SECTIONS_ONLY} The text is split in 8 places, for a total cost of 10485.`);
  assert.equal(serverReads(0, chunks[0], budgetOf(64)), "The server's chunks, chunk 1: sentences 1 to 4, 60 tokens. Its cost is 1165.");
  assert.equal(serverReads(1, { ...chunks[1], start: 4, end: 5, tokens: 70, over: true }, budgetOf(64)), "The server's chunks, chunk 2: sentence 5, 70 tokens, over the budget of 64: a sentence is never split. Its cost is 716.");
});

test("a model that adds tokens to every chunk: the bar says how many, and a chunk's reading names its sentences' share and the model's", () => {
  const d = lesson();
  const b = budgetOf(24, 2);
  const f = fill(d.units, b);
  const best = solve(d.units, b);
  const frames = story(d, b, f, best);
  assert.equal(frames[1].says, "A chunk may have at most 24 tokens: that is the budget. The bar above the text is that long. The mark on it is the target, 12 tokens, the size that costs nothing. The model adds 2 tokens of its own to every chunk, so the sentences of a chunk may have 22.");
  // Every chunk counts the 2: sentence 1 alone has 15 tokens, so its chunk has 17.
  assert.equal(f.pieces[0].tokens, 17);
  assert.equal(chunkReads("Greedy chunking", 0, f.pieces[0], false, b), `Greedy chunking, chunk 1: sentence 1, 17 tokens (15 of its sentences and 2 the model adds to every chunk). Boundary cost ${f.pieces[0].closing} + size penalty ${f.pieces[0].size} = ${f.pieces[0].cost}.`);
  assert.equal(chunkTokens(17, 0), "17 tokens");
  assert.equal(chunkTokens(1, 0), "1 token");
  // With no overhead the bar says nothing of it.
  assert.ok(!story(d, budgetOf(24), fill(d.units, budgetOf(24)), solve(d.units, budgetOf(24)))[1].says.includes("adds"));
});

test("the slider's sentence, at 59, 114, 256 and 20, where both rows are the same, and where only one is split", () => {
  const d = lesson();
  const s = (max: number) => {
    const x = at(d, max);
    return sliderSays(max, x.fill, x.best);
  };
  assert.equal(s(59), "At a budget of 59, optimal chunking splits after sentences 2, 4, 8 and 12, for a total of 4039. Greedy chunking splits after sentences 3, 7, 11 and 16, for 6688.");
  assert.equal(s(256), "At a budget of 256 the whole text fits in one chunk, with a size penalty of 440.");
  assert.equal(s(114), "At a budget of 114, optimal chunking splits after sentences 4 and 12, for a total of 1246. Greedy chunking splits after sentence 8, for 1915.");
  assert.equal(s(20), "At a budget of 20, optimal chunking splits in 15 places, for a total of 16490. Greedy chunking splits in 14 places, for 16690.");
  // At 213 the whole text fits, and it still costs less in two chunks near the target than in one twice as long.
  assert.equal(s(213), "At a budget of 213, optimal chunking splits after sentence 8, for a total of 401. Greedy chunking keeps the whole text in one chunk, for 1018.");
  const one = doc([10, 10, 20], ["sentence", "sentence", "paragraph"], [1000, 1000, 1000]);
  const x = at(one, 30);
  assert.equal(sliderSays(30, x.fill, x.best), `At a budget of 30, optimal chunking splits after sentence 2, for a total of ${x.best.total}. Greedy chunking gives the same chunks.`);
});

test("pointing reads a sentence, the last sentence and a chunk", () => {
  const d = lesson();
  assert.equal(sentenceReads(d, 4), 'Sentence 5: "His friends did not believe him." 7 tokens. The boundary after it costs 1000: no paragraph ends there.');
  assert.equal(sentenceReads(d, 3), 'Sentence 4: "Sentence 4." 16 tokens. The boundary after it costs 400: a paragraph ends there.');
  assert.equal(sentenceReads(d, 16), 'Sentence 17: "Sentence 17." 11 tokens. The text ends after it.');
  const { b, fill: f } = at(d, 64);
  assert.equal(chunkReads("Greedy chunking", 1, f.pieces[1], false, b), "Greedy chunking, chunk 2: sentences 5 to 9, 57 tokens. Boundary cost 1000 + size penalty 610 = 1610.");
  assert.equal(chunkReads("Greedy chunking", 3, f.pieces[3], true, b), "Greedy chunking, chunk 4: sentences 15 to 17, 37 tokens. It ends with the text, so its cost is the size penalty: 24.");
  // At 16 every sentence is a chunk, and sentence 8 has 17 tokens.
  const tight = at(d, 16);
  assert.equal(chunkReads("Optimal chunking", 7, tight.best.pieces[7], false, tight.b), "Optimal chunking, chunk 8: sentence 8, 17 tokens, over the budget of 16: a sentence is never split. Boundary cost 400 + size penalty 1265 = 1665.");
});

test("the line under the slider once the server has answered", () => {
  const d = lesson();
  const page = solve(d.units, budgetOf(59));
  const server: ServerChunk[] = page.pieces.map((p) => ({ start: p.start, end: p.end, tokens: p.tokens, cost: p.cost, reason: "", over: false }));
  assert.ok(agrees(page, server));
  assert.equal(askedSays(59, server, page), "At a budget of 59 the server splits the text after sentences 2, 4, 8 and 12, for a total of 4039: the same as the page.");
  const other = [{ ...server[0], end: 5 }, ...server.slice(2)];
  assert.ok(!agrees(page, other));
  assert.match(askedSays(59, other, page), /^At a budget of 59 the server splits the text after 5, 8 and 12, for a total of \d+\. The page's calculation splits it after 2, 4, 8 and 12, for 4039\. The figure now shows the server's chunks\.$/);
  // One chunk for the whole text, and more splits than a line can list.
  const whole = solve(d.units, budgetOf(256));
  const asServer = (p: typeof whole): ServerChunk[] => p.pieces.map((c) => ({ start: c.start, end: c.end, tokens: c.tokens, cost: c.cost, reason: "", over: c.over }));
  assert.equal(askedSays(256, asServer(whole), whole), "At a budget of 256 the server keeps the whole text in one chunk, for a total of 440: the same as the page.");
  const many = solve(d.units, budgetOf(20));
  assert.equal(askedSays(20, asServer(many), many), "At a budget of 20 the server splits the text in 15 places, for a total of 16490: the same as the page.");
  assert.match(askedSays(256, asServer(whole), page), /^At a budget of 256 the server keeps the whole text in one chunk, for a total of 440\. The page's calculation splits it after 2, 4, 8 and 12, for 4039\. /);
});

test("the tokens a model adds to every chunk are read off the server's first chunk, as the Rust programs read them", () => {
  const units = unitsOf([13, 7, 9], [1000, 1000, 0]);
  const chunk = (start: number, end: number, tokens: number): ServerChunk => ({ start, end, tokens, cost: 0, reason: "document_start", over: false });
  assert.equal(overheadOf(units, [chunk(0, 2, 22), chunk(2, 3, 11)]), 2);
  assert.equal(overheadOf(units, [chunk(0, 1, 13)]), 0, "a static model adds none");
  assert.equal(overheadOf(units, []), 0, "no chunk, nothing to read");
  assert.equal(overheadOf(units, [chunk(0, 2, 15)]), 0, "never under 0");
});

test("an overlong sentence stays whole without fitting the budget", () => {
  const d = doc([82], ["paragraph"], [1000]);
  const { b, fill: f, best } = at(d, 64);
  const said = story(d, b, f, best).map((frame) => frame.says);
  assert.match(said[1], /over the budget/);
  assert.match(said[3], /over the budget/);
  assert.match(said[5], /keeping overlong sentences whole/);
  assert.ok(!/fits in|within the budget/.test(said.join(" ")));
  assert.match(sliderSays(64, f, best), /exceeds the budget of 64/);
});
