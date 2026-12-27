// The lesson "Chunking as an exact optimization" held to its numbers,
// on the real model it names (docs/manual.md, Writing rules): a stack
// of each test's own serves potion-base-8M from the folder
// TURBO_E2E_LESSON_BUNDLES names, and every number the lesson states
// about what the reader sees is read off the page, off the block's Rust
// programs, or off one call of the test's own. Each is also found in the
// lesson's text, so neither can change alone: when a number in the
// lesson stops being true, the test that holds it fails and says which.
// Without the folder these tests are skipped.

import assert from "node:assert/strict";
import { test } from "node:test";
import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import type { Locator } from "playwright";
import { AnalysisService } from "../src/gen/turbo_analysis_pb.js";
import { annotationsOf, typedOf } from "../src/learn/analysis.js";
import { budgetOf, penalty } from "../src/viz/cuts.js";
import { boxes, frameCount, narration, narrations, quoted, run, seek, shownCommand, typedCommand } from "./lesson-page.js";
import {
  askButton,
  askServer,
  budget,
  candidates,
  captionTotal,
  chunksOf,
  cutTable,
  footOf,
  entries,
  LESSON,
  MAX,
  MODEL,
  note,
  onLesson,
  sentenceOf,
  sentenceReadings,
  serverTable,
  settled,
  slider,
  splitsOf,
  strip,
  TEXTS,
  walked,
  type TableChunk,
} from "./cuts-page.js";
import type { Stack } from "./stack.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const BIN = process.env.TURBO_E2E_BIN ?? "";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
const MODELS = [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`];
const says = LESSON.says;
const STORY = TEXTS.join("\n");
const ONE_LINE = TEXTS.join(" ");
const AROUND = ["# Around the world", ...TEXTS].join("\n");
const WATCH = "Watch both ways to split the text";
const BOUNDARY = "What a boundary costs";
const PENALTY = "The size penalty";
const TOTALS = "Compare the two totals";
const DYNAMIC = "Find the lowest total with dynamic programming";
const TERMINAL = "Optional: run it from a terminal";

/** "4, 8 and 12". */
const listed = (xs: number[]): string => (xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`);
/** A count as the lesson writes it: 65,536. */
const grouped = (n: number): string => n.toLocaleString("en-US");
const sum = (xs: number[]): number => xs.reduce((s, x) => s + x, 0);

/** Runs the cuts block on the lesson's text (or `text`) and gives every sentence's reading taken apart. */
async function sentences(cuts: Locator, text?: string): Promise<ReturnType<typeof sentenceOf>[]> {
  if (text !== undefined) await boxes(cuts).fill(text);
  await run(cuts);
  return (await sentenceReadings(cuts)).map(sentenceOf);
}

/** The two tables of the cuts block with their captions' totals. */
async function plans(cuts: Locator): Promise<{ greedy: TableChunk[]; best: TableChunk[]; greedyTotal: number; bestTotal: number }> {
  return {
    greedy: await chunksOf(cutTable(cuts, "fill")),
    best: await chunksOf(cutTable(cuts, "best")),
    greedyTotal: (await captionTotal(cutTable(cuts, "fill"))).total,
    bestTotal: (await captionTotal(cutTable(cuts, "best"))).total,
  };
}

/** The total at budget `max` of splitting the text after `splits`, worked out with viz/cuts.ts from the tokens and boundary costs the page shows for each sentence. */
function totalOf(read: ReturnType<typeof sentenceOf>[], splits: number[], max: number): number {
  const b = budgetOf(max);
  const ends = [...splits, read.length];
  let start = 0;
  let total = 0;
  for (const end of ends) {
    const tokens = sum(read.slice(start, end).map((r) => r.tokens));
    total += (end < read.length ? (read[end - 1].boundary ?? 0) : 0) + penalty(tokens, b);
    start = end;
  }
  return total;
}

/**
 * What the server gives for `text`, with at most `max` tokens a chunk or
 * with no budget at all: its sentences, each with the boundary after it,
 * and its chunks. One call through the test's own stack, in binary
 * protobuf, as the page makes its calls.
 */
async function called(stack: Stack, text: string, max?: number) {
  const client = createClient(AnalysisService, createConnectTransport({ baseUrl: stack.url, useBinaryFormat: true }));
  let complete = null;
  for await (const event of client.analyzeDocumentProgressive({ docId: "lesson", text, profile: "default-v1", model: MODEL, typedResult: {}, chunkBudget: max === undefined ? undefined : { maxTokens: max } })) {
    if (event.event.case === "complete") complete = event;
  }
  if (!complete) throw new Error("the stream ended without its final answer");
  const typed = typedOf(complete);
  const boundaries = annotationsOf(typed, "turbo:boundaries").map((a) => (a.value.case === "boundary" ? [a.value.value.cost, a.value.value.reason] : []));
  return {
    sentences: annotationsOf(typed, "turbo:sentences").map((a) => (a.value.case === "sentence" ? a.value.value.text : "")),
    boundaries,
    chunks: annotationsOf(typed, "turbo:chunks").flatMap((a) => (a.value.case === "chunk" && a.value.value.level === 0 ? [a.value.value] : [])).map((c) => ({ start: c.sentenceStart, end: c.sentenceEnd, tokens: c.modelTokens, over: c.overBudget })),
    contextLimit: (await client.capabilities({})).bundles.find((b) => b.name === MODEL)?.contextLimit,
  };
}

test("Watch both ways to split the text: 17 sentences and 213 tokens, a budget of 64 with its target at 32, costs of 400 and 1000, and where each way splits", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { cuts }) => {
    assert.ok(LESSON.headings.includes(WATCH));
    const read = await sentences(cuts);
    const tokens = sum(read.map((r) => r.tokens));
    assert.deepEqual([read.length, tokens], [17, 213]);
    assert.match(await note(cuts), /: 17 sentences, 213 tokens, 4 chunks at a budget of 64\.$/);
    says("The server finds 17 sentences in the text, counts the tokens of each one, and returns chunks of at most 64 tokens.");
    says("Each block is one sentence, and its width is its number of tokens. The text has 213.");
    const said = await narrations(cuts);
    assert.equal(said[0], "The text has 17 sentences and 213 tokens. Each block is one sentence, and its width is its number of tokens.");
    // The budget: four chunks or more.
    assert.equal(said[1], "A chunk may have at most 64 tokens: that is the budget. The bar above the text is that long. The mark on it is the target, 32 tokens, the size that costs nothing.");
    assert.equal(await strip(cuts).locator("text.bar-label").textContent(), "budget 64 tokens");
    assert.equal(Math.ceil(tokens / MAX), 4);
    says("The bar above the text is that long, so the text needs at least four chunks.");
    // The boundary costs.
    assert.equal(said[2], "Every boundary between two sentences has a cost: 400 where a paragraph ends and 1000 between two sentences of one paragraph.");
    says("Every boundary between two sentences has a cost: 400 where a paragraph ends, and 1000 in the middle of one.");
    // Greedy chunking, and its second chunk.
    const { greedy, best, greedyTotal, bestTotal } = await plans(cuts);
    assert.deepEqual(splitsOf(greedy), [4, 9, 14]);
    assert.equal(said[3], "Greedy chunking adds sentences to a chunk until the next one would not fit, then starts a new chunk. It splits the text after sentences 4, 9 and 14. Those boundaries cost 400, 1000 and 1000.");
    says("It splits the text after sentences 4, 9 and 14.");
    assert.deepEqual([greedy[1].start + 1, greedy[1].end], [5, 9]);
    assert.equal(read[8].text, "A detective was waiting at Suez.");
    assert.equal(read[7].because, "a paragraph ends there", "the paragraph about the bet ends before the second chunk's last sentence");
    assert.ok(read[4].text.startsWith("His friends did not believe him.") && read[5].text.startsWith("He bet twenty thousand pounds"));
    says("It has the whole paragraph about the bet and then `A detective was waiting at Suez.`, the first sentence of the next paragraph, so one vector has to stand for both.");
    assert.ok(read[greedy[2].start].text.startsWith("Fix had a description of the bank robber"), read[greedy[2].start].text);
    says("The chunk after it starts with `Fix had a description of the bank robber`.");
    assert.ok(!read.slice(greedy[2].start, greedy[2].end).some((r) => /detective|Suez/.test(r.text)), "nothing in that chunk says who Fix is or where they wait");
    says("Nothing in it says who Fix is, or where he is waiting.");
    // The size penalty.
    assert.equal(
      said[4],
      "A chunk also has a size penalty. It is 0 at the target, 32 tokens, and grows with the distance from it. These chunks have 60, 57, 59 and 37 tokens, so their penalties are 765, 610, 711 and 24. With the boundary costs, the total is 4510.",
    );
    assert.equal(greedyTotal, 4510);
    says("It is 0 at the target, 32 tokens, and grows with the distance from it. With the penalties, greedy chunking costs 4510.");
    // Optimal chunking: a chunk a paragraph.
    assert.deepEqual([splitsOf(best), bestTotal], [[4, 8, 12], 3106]);
    assert.equal(
      said[5],
      "The server splits the text after sentences 4, 8 and 12. The boundaries cost 400 each, the size penalties are 765, 316, 165 and 660, and the total is 3106. No other way to split this text within the budget costs less.",
    );
    says("The server splits the text after sentences 4, 8 and 12, for 3106. No other way to split it within the budget costs less.");
    assert.deepEqual(splitsOf(best), read.filter((r) => r.because === "a paragraph ends there").map((r) => r.i), "the server splits where the paragraphs end");
    assert.equal(best.length, TEXTS.length);
    says("The server's chunks are the four paragraphs.");
    // The block's caption gives both totals before anything runs.
    assert.equal(LESSON.captions[0], `Seventeen sentences with the cost of every boundary between them, and two ways to split them into chunks of at most ${MAX} tokens, with greedy chunking at a cost of ${greedyTotal} and optimal chunking at ${bestTotal}.`);
  });
});

test("What a boundary costs: each kind of boundary on the page costs what the lesson's table says", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { cuts }, _errors, stack) => {
    const table = new Map(LESSON.table(BOUNDARY).map(([where, cost]) => [where, Number(cost)]));
    assert.deepEqual(
      [...table],
      [
        ["where a section ends", 0],
        ["where a paragraph ends", 400],
        ["between two sentences of one paragraph", 1000],
        ["after a heading", 4400],
      ],
    );
    says("`UNIT` is 1000.");
    const read = await sentences(cuts);
    const boundaries = read.slice(0, -1);
    const paragraph = boundaries.filter((r) => r.because === "a paragraph ends there");
    const sentence = boundaries.filter((r) => r.because === "no paragraph ends there");
    assert.deepEqual(paragraph.map((r) => r.i), [4, 8, 12]);
    assert.equal(sentence.length, 13);
    assert.equal(paragraph.length + sentence.length, boundaries.length, "every boundary is one of the two kinds");
    for (const r of paragraph) assert.equal(r.boundary, table.get("where a paragraph ends"), `the boundary after sentence ${r.i}`);
    for (const r of sentence) assert.equal(r.boundary, table.get("between two sentences of one paragraph"), `the boundary after sentence ${r.i}`);
    assert.equal(boundaries.length, 16);
    says("In this text, 3 of the 16 boundaries are the end of a paragraph and cost 400. The other 13 cost 1000.");
    assert.equal(await strip(cuts).locator("g.turbo-cut-post.reason-paragraph").count(), 3);
    assert.equal(await strip(cuts).locator("g.turbo-cut-post.reason-sentence").count(), 13);
    assert.deepEqual(await strip(cuts).locator("g.turbo-cut-scale text.scale-num").allTextContents(), ["400", "1000"]);
    // A heading: the boundary after it costs 4000 more than the end of a paragraph.
    const headed = await sentences(cuts, AROUND);
    assert.equal(headed[0].text, "# Around the world");
    assert.equal(headed[0].boundary, table.get("after a heading"));
    assert.equal(headed[0].because, "it is a heading, and a heading stays with its text");
    assert.equal(await strip(cuts).locator("g.turbo-cut-post.towers text.tower-price").textContent(), "4400");
    says("A heading ends like a paragraph, which costs 400, and `after_heading` adds 4000.");
    assert.ok(4400 > 4 * 1000);
    says("to split them costs more than four splits in the middle of a paragraph.");
    // The end of a section, and of a list's item: no box of the page holds a list, so the server is asked.
    const trip = await called(stack, "# Trip\n\nHe left.\n\n## Suez\n\nFix waited.\n\n## Bombay\n\nThe train went on.\n", MAX);
    assert.deepEqual(trip.sentences, ["# Trip", "He left.", "## Suez", "Fix waited.", "## Bombay", "The train went on."]);
    assert.deepEqual(trip.boundaries.slice(0, 5), [[4400, "paragraph"], [0, "section"], [4400, "paragraph"], [0, "section"], [4400, "paragraph"]]);
    says("A new heading usually ends the section before it, which costs 0,");
    const list = await called(stack, "He packed little.\n\n- A carpet bag.\n- Two shirts.\n- A roll of banknotes.\n\nThen he left.\n", MAX);
    assert.deepEqual(list.sentences, ["He packed little.", "- A carpet bag.", "- Two shirts.", "- A roll of banknotes.", "Then he left."]);
    assert.deepEqual(list.boundaries.slice(0, 4), [[400, "paragraph"], [400, "paragraph"], [400, "paragraph"], [400, "paragraph"]]);
    says("every item of a list contains a paragraph, so the boundary after it costs 400.");
  });
});

test("The size penalty: its formula, the lesson's worked example and its table of distances, and the penalty of every chunk on the page", { skip: !BUNDLES }, async () => {
  const b = budgetOf(MAX);
  assert.equal(b.target, 32);
  says("The target is half the maximum unless the request sets another, so it is 32 tokens here.");
  assert.equal(b.weight, 1000);
  says("`size_weight` is 1000 unless the request sets another.");
  assert.equal(penalty(60, b), 765);
  says("The first paragraph has 60 tokens, 28 more than the target:");
  const fence = LESSON.fences(PENALTY, "text")[0].trim();
  assert.equal(fence, `1000 × 28² / 32²  =  ${1000 * 28 * 28} / ${32 * 32}  =  ${((1000 * 28 * 28) / (32 * 32)).toFixed(1)}, rounded down to ${penalty(60, b)}`);
  // The table, below the target and above it.
  const distances = LESSON.table(PENALTY).map(([off, pays]) => [Number(off.replace(" tokens", "")), Number(pays)]);
  assert.deepEqual(distances, [4, 8, 16, 28, 32].map((off) => [off, penalty(b.target + off, b)]));
  for (const [off, pays] of distances) assert.equal(penalty(b.target - off, b), pays, `${off} tokens under the target`);
  assert.deepEqual([b.target + 32, penalty(MAX, b)], [MAX, 1000]);
  says("The last row is a chunk of 64 tokens, the largest the budget allows. Its penalty is as high as the cost of one split in the middle of a paragraph.");
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { cuts }) => {
    await run(cuts);
    const { greedy, best } = await plans(cuts);
    for (const plan of [greedy, best]) {
      assert.deepEqual([plan[0].tokens, plan[0].penalty], [60, 765], "the chunk of the first paragraph");
      const last = plan[plan.length - 1];
      assert.deepEqual([last.boundary, last.cost], [0, last.penalty], "the cost of the last chunk is its penalty");
    }
    says("A chunk costs the boundary it ends at plus its size penalty. The last chunk ends where the text ends, so its cost is the penalty alone.");
    for (const c of [...greedy, ...best]) assert.equal(c.penalty, penalty(c.tokens, b), c.cells.join(" | "));
  });
});

test("Compare the two totals: both tables cell for cell with their sums, and the prose's 2400, 1200, 2110, 1906 and 4200", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { cuts }) => {
    await run(cuts);
    const p = await plans(cuts);
    for (const [nth, name, rows, total] of [
      [0, "greedy chunking", p.greedy, p.greedyTotal],
      [1, "optimal chunking", p.best, p.bestTotal],
    ] as [number, string, TableChunk[], number][]) {
      const lesson = LESSON.table(TOTALS, nth);
      const sums = lesson[lesson.length - 1];
      assert.deepEqual(
        rows.map((c) => c.cells),
        lesson.slice(0, -1),
        `the lesson's table of ${name}`,
      );
      // The lesson's last row is the page's rows added up, and the caption's total.
      const added = ["", "", String(sum(rows.map((c) => c.tokens))), String(sum(rows.map((c) => c.boundary ?? 0))), String(sum(rows.map((c) => c.penalty ?? 0))), String(sum(rows.map((c) => c.cost)))];
      assert.deepEqual(sums, added, `the sums of ${name}`);
      assert.equal(sums[5], String(total));
      // The page's table ends with the same sums.
      assert.deepEqual(await footOf(cutTable(cuts, nth === 0 ? "fill" : "best")), ["total", ...sums.slice(2)], `the sums of ${name} on the page`);
    }
    const [gb, bb, gp, bp] = [sum(p.greedy.map((c) => c.boundary ?? 0)), sum(p.best.map((c) => c.boundary ?? 0)), sum(p.greedy.map((c) => c.penalty ?? 0)), sum(p.best.map((c) => c.penalty ?? 0))];
    assert.deepEqual([gb, bb, gp, bp], [2400, 1200, 2110, 1906]);
    assert.equal(p.greedy.slice(0, -1).filter((c) => c.boundary === 1000).length, 2, "two of the greedy boundaries are in the middle of a paragraph");
    says("The greedy boundaries cost 2400, because two of them are in the middle of a paragraph. The server's cost 1200.");
    says("their penalties add up to 2110, and the server's to 1906.");
    assert.deepEqual([p.greedy.length, p.best.length, p.greedy[0].cells], [4, 4, p.best[0].cells]);
    says("Both ways make four chunks, and the first chunk is the same.");
    // Every chunk at 32 tokens: about seven chunks and six splits, and only three boundaries cost 400.
    const read = (await sentenceReadings(cuts)).map(sentenceOf);
    const chunks = Math.round(213 / 32);
    const lowest = read.slice(0, -1).map((r) => r.boundary ?? 0).sort((a, b) => a - b).slice(0, chunks - 1);
    assert.deepEqual([chunks, chunks - 1, lowest.filter((x) => x === 400).length, sum(lowest)], [7, 6, 3, 4200]);
    says("That takes about seven chunks, so six splits, and only three boundaries cost 400. The splits alone would cost 4200. The lowest total is a balance between the two costs, and here it is 3106.");
  });
});

test("Change the budget: every budget the lesson names gives its splits, chunks and totals, and the server agrees at each", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (page, { cuts }) => {
    const read = await sentences(cuts);
    assert.deepEqual([await slider(cuts).getAttribute("min"), await slider(cuts).getAttribute("max")], ["16", "256"]);
    assert.equal(await askButton(cuts).textContent(), "Ask the server at 64");
    says("click the button next to the box, **Ask the server at 64**. The number on the button follows the budget.");
    const at = async (max: number): Promise<{ greedy: TableChunk[]; best: TableChunk[]; greedyTotal: number; total: number; says: string }> => {
      await budget(cuts, max);
      await settled(page);
      assert.equal(await askButton(cuts).textContent(), `Ask the server at ${max}`);
      const p = await plans(cuts);
      const narrated = (await narration(cuts).textContent()) ?? "";
      // At every budget the server, asked, gives the page's chunks.
      const answer = await askServer(cuts);
      const after = splitsOf(p.best);
      // More than six splits are counted, not listed.
      const where = after.length > 6 ? `in ${after.length} places` : `after ${after.length === 1 ? "sentence" : "sentences"} ${listed(after)}`;
      const does = after.length ? `splits the text ${where}` : "keeps the whole text in one chunk";
      assert.equal(answer, `At a budget of ${max} the server ${does}, for a total of ${p.bestTotal}: the same as the page.`);
      return { greedy: p.greedy, best: p.best, greedyTotal: p.greedyTotal, total: p.bestTotal, says: narrated };
    };
    await budget(cuts, 120);
    const replay = await narrations(cuts);
    assert.match(replay[1], /120 tokens.*target, 60 tokens/);
    assert.match(replay[5], /page.*after sentences 4 and 12.*1141/);
    assert.ok(!/server|3106/.test(replay[5]));
    await askServer(cuts);
    assert.match((await narrations(cuts))[5], /server.*after sentences 4 and 12.*1141/);
    // 60, then 59.
    assert.equal(sum(read.slice(0, 4).map((r) => r.tokens)), 60);
    const sixty = await at(60);
    assert.deepEqual([splitsOf(sixty.best), sixty.total], [[4, 8, 12], 3765]);
    says("The first paragraph has 60 tokens. At 60 it fits in one chunk, and the text is split after sentences 4, 8 and 12, for 3765.");
    const fiftyNine = await at(59);
    assert.deepEqual([splitsOf(fiftyNine.best), fiftyNine.total], [[2, 4, 8, 12], 4039]);
    says("At 59 it no longer fits. The server adds a split after sentence 2, and the total goes up to 4039.");
    assert.equal(fiftyNine.says, "At a budget of 59, optimal chunking splits after sentences 2, 4, 8 and 12, for a total of 4039. Greedy chunking splits after sentences 3, 7, 11 and 16, for 6688.");
    // 113, then 114.
    const before = await at(113);
    assert.deepEqual(splitsOf(before.best), [4, 8, 12]);
    const after = await at(114);
    assert.deepEqual([splitsOf(after.best), after.best[1].tokens, after.total], [[4, 12], 95, 1246]);
    assert.ok(after.best[1].tokens <= 113, "the new chunk would have fitted at 113");
    says("At 114 the split after sentence 8 disappears, and not because of the maximum: the new chunk has 95 tokens and would have fitted before.");
    assert.deepEqual([budgetOf(113).target, budgetOf(114).target], [56, 57]);
    says("Half of 113 is 56, rounded down, and half of 114 is 57.");
    assert.deepEqual([sum(read.slice(4, 8).map((r) => r.tokens)), sum(read.slice(8, 12).map((r) => r.tokens))], [50, 45]);
    assert.deepEqual([totalOf(read, [4, 12], 114), totalOf(read, [4, 8, 12], 114)], [1246, 1261]);
    assert.ok(totalOf(read, [4, 8, 12], 113) < totalOf(read, [4, 12], 113), "at 113 the split after sentence 8 still pays");
    says("With a target of 57, that one chunk costs less than two of 50 and 45 tokens with a split between them: 1246 in all, and not 1261.");
    // 213: the text fits, and is still split.
    const fits = await at(213);
    assert.deepEqual([splitsOf(fits.best), fits.best.map((c) => c.tokens), fits.best[0].boundary, fits.total], [[8], [110, 103], 400, 401]);
    assert.deepEqual([fits.greedy.length, fits.greedy[0].tokens, fits.greedy[0].penalty, budgetOf(213).target], [1, 213, 1018, 106]);
    says("The whole text fits in one chunk, and the server still splits it, after sentence 8.");
    says("One chunk of 213 tokens is so far from the target, 106, that its penalty is 1018. Two chunks of 110 and 103 tokens cost 401, and 400 of that is the split.");
    // The right end.
    const right = await at(256);
    assert.deepEqual([right.best.length, right.best[0].tokens, right.best[0].penalty, right.total], [1, 213, 440, 440]);
    assert.equal(right.says, "At a budget of 256 the whole text fits in one chunk, with a size penalty of 440.");
    says("At 256, the right end of the slider, the text is one chunk with a penalty of 440.");
    // The left end.
    const left = await at(16);
    assert.equal(left.best.length, read.length);
    assert.ok(left.best.every((c) => c.end - c.start === 1), "every sentence is a chunk of its own");
    assert.deepEqual(left.best.filter((c) => c.over).map((c) => [c.start + 1, c.tokens]), [[8, 17]]);
    const hatched = await strip(cuts).locator("g.row-best rect.hatch").evaluateAll((rs) => rs.filter((r) => (r as SVGElement).style.display !== "none").length);
    assert.equal(hatched, 1, "the picture marks one chunk as over the budget");
    says("At 16, the left end, every sentence is a chunk of its own. Sentence 8 has 17 tokens, and a sentence is never split, so its chunk is marked as over the budget.");
  });
});

test("Change the budget: a request without a budget gets chunks as long as potion-base-8M reads at once, 8192 tokens, and the story is one chunk", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, _blocks, _errors, stack) => {
    says("A request without a budget gets chunks as long as the model can read at once, 8192 tokens for `potion-base-8M`. The whole story is then one chunk.");
    // The page has no way to send no budget.
    const got = await called(stack, TEXTS.join("\n\n"));
    assert.equal(got.contextLimit, 8192);
    assert.deepEqual(got.chunks, [{ start: 0, end: 17, tokens: 213, over: false }]);
  });
});

test("Find the lowest total: 16 boundaries, 65,536 ways, 47,146 within the budget, 70 candidate chunks, and the worked entry of sentence 9", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { cuts, solve }) => {
    const read = await sentences(cuts);
    const boundaries = read.length - 1;
    assert.equal(boundaries, 16);
    says(`The text has ${boundaries} boundaries, and each one is a split or it isn't, which makes ${grouped(2 ** boundaries)} ways.`);
    await run(solve);
    const n = read.length;
    const said = await narrations(solve);
    assert.equal(said[0], "The table has one entry for each sentence: the lowest cost of splitting the text from that sentence on. It is filled from the last sentence back.");
    says("The table has one entry for each sentence: the lowest cost of splitting the text from that sentence on. It is filled from the last sentence back,");
    assert.equal(said[n + 2], "70 candidate chunks were enough to fill the table. There are 47,146 ways to split these 17 sentences within the budget, and none of them costs less than 3106.");
    assert.deepEqual(await solve.locator("p.turbo-solve-sum").allTextContents(), ["Split after sentences 4, 8 and 12: total cost 3106.", "70 candidate chunks compared. 47,146 ways to split the text within the budget."]);
    says("In 47,146 of them every chunk is within the budget.");
    says("The server compares 70 chunks.");
    const table = await entries(solve);
    assert.equal(sum(table.map((e) => e.candidates)), 70);
    // Sentence 9: the frame that fills its entry, candidate by candidate, against the lesson's table.
    assert.equal(read[8].text, "A detective was waiting at Suez.");
    says("Take sentence 9, `A detective was waiting at Suez.` A chunk that starts there can end after sentence 9, 10, 11, 12 or 13. With sentence 14 it would have 66 tokens, too many for the budget.");
    assert.equal(sum(read.slice(8, 14).map((r) => r.tokens)), 66);
    await seek(solve, 1 + n - 9);
    const shown = await candidates(solve);
    const figure = shown.map((t, k) => {
      const m = /^(\d+) \+ (\d+) \+ (\d+) = (\d+)$/.exec(t.sum);
      if (!m) throw new Error(`a candidate of sentence 9 with no sum on it: ${t.sum}`);
      return [String(9 + k), m[1], m[2], m[3], m[4]];
    });
    assert.deepEqual(figure, LESSON.table(DYNAMIC), "the lesson's table and the candidates of sentence 9");
    assert.equal(
      (await narration(solve).textContent()) ?? "",
      "A chunk that starts at sentence 9 can end after sentence 9, 10, 11, 12 or 13. Ending after 12 costs the least: 400 for the boundary, 165 for the size and 660 for the rest, which is already in the table. The entry for sentence 9 is 1225.",
    );
    assert.equal(9 + shown.findIndex((t) => t.best), 12);
    const [eleven, twelve] = [Number(figure[2][4]), Number(figure[3][4])];
    assert.deepEqual([sum(read.slice(8, 11).map((r) => r.tokens)), figure[2][2], eleven - twelve], [35, "8", 807]);
    says("Ending after sentence 11 gives a chunk of 35 tokens with a penalty of only 8. It still costs 807 more than ending after 12, because it splits a paragraph and the rest costs more.");
    assert.ok(figure[2][1] === "1000" && Number(figure[2][3]) > Number(figure[3][3]), "it splits a paragraph, and its rest costs more");
    says("So the entry for sentence 9 is 1225, and the table remembers that its chunk ends after sentence 12.");
    // The rest of each candidate is the entry of the sentence after it.
    for (const row of figure) assert.equal(row[3], String(table.find((e) => e.from === Number(row[0]) + 1)?.total), `the rest after sentence ${row[0]}`);
    says("The rest is the entry for the sentence after the chunk, which is in the table already.");
    // Read from the front.
    assert.equal(table.find((e) => e.from === 1)?.total, 3106);
    says("When the table reaches sentence 1, its entry is the answer: 3106.");
    assert.deepEqual(walked(said[n + 1]), [
      [1, 4],
      [5, 8],
      [9, 12],
      [13, null],
    ]);
    says("The one from sentence 1 ends after 4, the one from 5 after 8, the one from 9 after 12, and the one from 13 at the end of the text.");
  });
});

test("What exact does and doesn't mean: top-level sections are split separately, a sentence stays whole, and a table or code stays whole while nothing in it reads as a sentence's end", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { cuts, solve }, _errors, stack) => {
    const spans = (got: Awaited<ReturnType<typeof called>>): string[] => got.chunks.map((c) => got.sentences.slice(c.start, c.end).join(" / "));
    // Two top-level sections, and text before the first heading: far under the budget, and never one chunk.
    assert.deepEqual(spans(await called(stack, "# One\n\nHe left.\n\n# Two\n\nShe stayed.\n", MAX)), ["# One / He left.", "# Two / She stayed."]);
    assert.deepEqual(spans(await called(stack, "He left.\n\n# Two\n\nShe stayed.\n", MAX)), ["He left.", "# Two / She stayed."]);
    says("text before the first heading counts as one too. The server splits each of them separately and never puts two into one chunk, however short they are.");
    // Sections under one heading may share a chunk.
    assert.equal((await called(stack, "# Trip\n\nHe left.\n\n## Suez\n\nFix waited.\n\n## Bombay\n\nThe train went on.\n", MAX)).chunks.length, 1);
    says("A section is top-level when its heading isn't under another heading,");
    const two = ["# India", TEXTS[3], "# Suez", TEXTS[2]].join("\n");
    await boxes(cuts).fill(two);
    await run(cuts);
    assert.equal(await serverTable(cuts).count(), 1);
    await boxes(solve).fill(two);
    await run(solve, ".turbo-answer table.turbo-solve-table");
    for (const block of [cuts, solve]) assert.match((await block.locator(".turbo-answer .turbo-says").textContent()) ?? "", /so this figure shows only the server's chunks\./);
    says("For a text with more than one, the two figures show only the server's chunks,");
    // A table and code with no full stop in them: one sentence each, whole even over the budget.
    const fares = await called(stack, "# Fares\n\n| Leg | Days |\n|---|---|\n| London to Suez | 7 |\n| Suez to Bombay | 13 |\n| Bombay to Calcutta | 3 |\n", 16);
    assert.equal(fares.sentences.length, 2);
    assert.ok(fares.sentences[1].startsWith("| Leg | Days |") && fares.sentences[1].endsWith("| 3 |"), fares.sentences[1]);
    assert.ok(fares.chunks[1].tokens > 16 && fares.chunks[1].over, "the whole table is one chunk, over the budget");
    const bet = await called(stack, "Some code follows.\n\n```rust\nlet days = 80;\nlet bet = 20000;\nlet spent = days * bet;\n```\n\nThat was it.\n", 16);
    assert.equal(bet.sentences.length, 3);
    assert.ok(bet.sentences[1].startsWith("```rust") && bet.sentences[1].endsWith("```"), bet.sentences[1]);
    // With full stops in them they are several sentences, and are split.
    const notes = await called(stack, "# Fares\n\n| Leg | Note |\n|---|---|\n| Suez | Fix waited. Fogg left. |\n| Bombay | The train went on. Nobody saw Fix. |\n", 24);
    assert.ok(notes.sentences.length > 2, `the table is ${notes.sentences.length - 1} sentences`);
    assert.ok(notes.chunks.length > 1 && notes.chunks[0].end > 1, "a chunk ends inside the table");
    const comments = await called(stack, "Some code follows.\n\n```rust\n// He bets first. Then he leaves.\nlet days = 80;\n// He wins. Nobody expected it.\nlet bet = 20000;\n```\n\nThat was it.\n", 16);
    assert.ok(comments.sentences.length > 3, `the code is ${comments.sentences.length - 2} sentences`);
    says("In these figures, a table or a block of code can be split where the server sees a sentence end.");
  });
});

test("Where to go next: the story as one paragraph is split after 3, 7, 10 and 14 for 4633, where greedy chunking costs 5110", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { cuts }) => {
    const read = await sentences(cuts, ONE_LINE);
    assert.ok(read.slice(0, -1).every((r) => r.boundary === 1000 && r.because === "no paragraph ends there"), "every boundary costs 1000");
    says("In a text typed as one paragraph every boundary costs 1000, so the size penalties decide between plans with the same number of splits.");
    says("Join the four paragraphs into one line, so that every boundary costs 1000.");
    const p = await plans(cuts);
    const sizes = p.best.map((c) => c.tokens);
    assert.deepEqual([splitsOf(p.best), p.best.length, Math.min(...sizes), Math.max(...sizes), p.bestTotal, p.greedyTotal], [[3, 7, 10, 14], 5, 37, 49, 4633, 5110]);
    says("It splits after sentences 3, 7, 10 and 14: five chunks of 37 to 49 tokens, for 4633. Greedy chunking costs 5110.");
  });
});

test("Where to go next: with the heading # Around the world first, one chunk of 64 and two of 32 both cost 1400, and the table takes the earlier end at sentence 1", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { cuts, solve }) => {
    says("Put the line `# Around the world` above the first paragraph in both boxes. If you have changed them, **The lesson's own** brings the original text back.");
    assert.equal(await cuts.locator("button.turbo-reset").textContent(), "The lesson's own");
    const read = await sentences(cuts, AROUND);
    assert.deepEqual([read[0].i, read[0].text, read[0].boundary], [1, "# Around the world", 4400]);
    // Heading and first paragraph: 64 tokens, in one chunk or in two of 32.
    assert.equal(sum(read.slice(0, 5).map((r) => r.tokens)), 64);
    says("The heading and the paragraph have 64 tokens together.");
    const p = await plans(cuts);
    assert.deepEqual([p.greedy[0].start, p.greedy[0].end, p.greedy[0].tokens, p.greedy[0].boundary, p.greedy[0].penalty, p.greedy[0].cost], [0, 5, 64, 400, 1000, 1400]);
    says("As one chunk they cost 400 for the boundary and 1000 for the size.");
    assert.deepEqual(
      p.best.slice(0, 2).map((c) => [c.tokens, c.boundary, c.penalty]),
      [
        [32, 1000, 0],
        [32, 400, 0],
      ],
    );
    assert.equal(p.best[0].cost + p.best[1].cost, 1400);
    says("As two chunks of 32 they cost 1000 and 400 for the boundaries, and nothing for the size. That is a tie.");
    // The tie, in the second figure, at sentence 1.
    await boxes(solve).fill(AROUND);
    await run(solve);
    const n = read.length;
    await seek(solve, n);
    const shown = await candidates(solve);
    const totals = shown.map((t) => Number(/(\d+)$/.exec(t.sum)?.[1]));
    const best = shown.findIndex((t) => t.best);
    assert.equal(best + 1, 3, "the best chunk from sentence 1 ends after sentence 3");
    assert.equal(totals[4], totals[best], "the chunk that ends after sentence 5 has the same total");
    assert.match((await narration(solve).textContent()) ?? "", /^A chunk that starts at sentence 1 can end .* Ending after 3 costs the least: .* Ending after 5 costs the same, and the earlier end is kept\. The entry for sentence 1 is \d+\.$/);
    says("Look at sentence 1 in the second figure: which end does the server take?");
    says("When two ways cost the same, the server takes the one with the shorter chunk where they first differ");
    assert.deepEqual(splitsOf(p.best).slice(0, 2), [3, 5], "the server's own chunks are the two of 32");
  });
});

test("Where to go next: a sentence longer than the budget is a chunk of its own, marked as over the budget, with the penalty of its size", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { cuts, solve }) => {
    says("Add a sentence of more than 64 tokens and find its chunk. How high is the penalty?");
    says("One that is longer than the budget is a chunk of its own, and the answer marks it `over_budget`.");
    const long = `He crossed ${Array.from({ length: 40 }, (_, i) => `river ${i + 1}`).join(" and ")} on his way.`;
    const text = `${STORY}\n${long}`;
    const read = await sentences(cuts, text);
    const last = read[read.length - 1];
    assert.ok(last.tokens > MAX, `the long sentence has ${last.tokens} tokens`);
    const pays = penalty(last.tokens, budgetOf(MAX));
    for (const row of ["fill", "best"] as const) {
      const chunks = await chunksOf(cutTable(cuts, row));
      const over = chunks.filter((c) => c.over);
      assert.equal(over.length, 1, `${row}: one chunk over the budget`);
      assert.deepEqual([over[0].start, over[0].end, over[0].tokens, over[0].penalty], [read.length - 1, read.length, last.tokens, pays]);
    }
    await boxes(solve).fill(text);
    await run(solve);
    await seek(solve, 1);
    assert.equal(
      (await narration(solve).textContent()) ?? "",
      `Sentence ${read.length} is a chunk by itself. It has ${last.tokens} tokens, over the budget of ${MAX}, and a sentence is never split. Its size penalty is ${pays}, and the text ends there. The entry for sentence ${read.length} is ${pays}.`,
    );
    // No way of splitting keeps that sentence within the budget: the count says which ways it counts.
    const frames = await frameCount(solve);
    await seek(solve, frames - 1);
    const within = `with no chunk over the budget except sentence ${read.length}, which is over it by itself`;
    assert.match((await narration(solve).textContent()) ?? "", new RegExp(`^\\d+ candidate chunks were enough to fill the table\\. There are [\\d,]+ ways to split these ${read.length} sentences ${within}, and none of them costs less than \\d+\\.$`));
    assert.match((await solve.locator("p.turbo-solve-sum").nth(1).textContent()) ?? "", new RegExp(` ways to split the text ${within}\\.$`));
  });
});

test("the lesson's two Rust programs, run with the lesson's command, print what the lesson shows, and take what the blocks take", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { cuts, solve }, _errors, stack) => {
    const [cutsCommand] = LESSON.fences(TERMINAL, "sh");
    const [cutsOut, solveOut] = LESSON.fences(TERMINAL, "text");
    says("Replace `--example cuts` with `--example solve`, and it fills the table with the library's own optimizer and prints it, last sentence first:");
    const solveCommand = cutsCommand.replace("--example cuts", "--example solve");
    for (const [block, example, lessonCommand, out] of [
      [cuts, "cuts", cutsCommand, cutsOut],
      [solve, "solve", solveCommand, solveOut],
    ] as [Locator, string, string, string][]) {
      // The block's own command passes what the lesson's passes: the texts, the budget, and the model the block runs.
      const shown = await shownCommand(block);
      assert.deepEqual(quoted(shown).filter((v) => v !== MODEL && v !== String(MAX)), quoted(lessonCommand), `the lesson's ${example} command passes the texts the block's does`);
      assert.ok(shown.includes(` --max-tokens '${MAX}'`) && lessonCommand.includes(`--max-tokens ${MAX} `), `the budget: ${shown}\n${lessonCommand}`);
      // With one model served the block has no menu and names none, and the program asks for the server's first: the lesson's.
      assert.ok(shown.endsWith(` --model '${MODEL}'`) || !shown.includes("--model"), `the model: ${shown}`);
      assert.ok(lessonCommand.includes(`--model ${MODEL} `), lessonCommand);
      // The lesson's own command, typed against the test's server, prints the lesson's output exactly.
      assert.equal(await typedCommand(lessonCommand.trimEnd(), example, stack.grpc, BIN), out, `the ${example} program prints what the lesson shows`);
    }
    // The solve program's table is the page's, row for row.
    await run(solve);
    const page = (await entries(solve)).map((e) => e.cells);
    const printed = solveOut
      .split("\n")
      .filter((l) => /^\s+\d+\s/.test(l))
      .map((l) => l.trim().split(/\s{2,}/));
    assert.deepEqual(printed, page, "the solve program's table and the page's");
    assert.ok(solveOut.endsWith("split after 4, 8, 12: total 3106\n70 candidate chunks, 47146 ways to split the text\n"));
    assert.equal(sum(page.map((cells) => Number(cells[1]))), 70);
    says("The candidates of a row are the chunks that can start at its sentence. There are 70 in all.");
    // The cuts program's tables are the page's, and its first line has the note's numbers.
    await run(cuts);
    const p = await plans(cuts);
    const parts = cutsOut.split("\n\n").slice(1);
    for (const [k, [name, rows]] of ([["greedy chunking", p.greedy], ["optimal chunking (the server's chunks)", p.best]] as [string, TableChunk[]][]).entries()) {
      assert.ok(parts[k].startsWith(`${name}\n`), parts[k]);
      const lines = parts[k].split("\n").filter((l) => /^\s+\d+\s/.test(l));
      assert.deepEqual(
        lines.map((l) => l.trim().split(/\s+/)),
        rows.map((c) => [c.cells[0], c.cells[1].replace(" to ", "-"), ...c.cells.slice(2)]),
        `the cuts program's ${name} and the page's`,
      );
    }
    assert.ok(cutsOut.startsWith(`${MODEL}: 17 sentences, 213 tokens, at most ${MAX} a chunk, target ${budgetOf(MAX).target}\n`));
    if (SHOTS) await cuts.screenshot({ path: `${SHOTS}/learn-cuts-real.png` });
  });
});
